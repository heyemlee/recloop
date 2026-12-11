"""Check a two-GPU machine before the deep ranker trains there (design §24.3: KuaiRand-27K on
two T4s with DDP): the versions, whether every GPU runs this torch's kernels, NCCL, and short
DDP runs of a ranker-shaped model with one process and then with two.

Standalone: torch, numpy and the standard library only, so it runs with the training machine's
own torch (not ml/uv.lock's), from a clone or as a single copied file:

    python ml/deep_ranker/ddp_check.py [--out ddp_check.json] [--steps 100] [--batch 4096]
    python ml/deep_ranker/ddp_check.py --cpu        (gloo on the CPU: a smoke run anywhere)

  1. environment: Python, torch, CUDA, cuDNN, NCCL, the driver, the GPUs' PCIe links, peer
     access and topology, every GPU's name, compute capability and memory, the CUDA
     architectures this torch was built for, CPUs, memory and free disk;
  2. kernels: a matmul and an fp16 autocast matmul on every GPU (a GPU this torch has no kernels
     for fails here, with "no kernel image is available");
  3. DDP: for each item vocabulary (--vocabs), the same model and per-process batch trained for
     --steps steps with 1 process, then with 2 (each a torchrun launch): samples per second,
     peak memory, and whether every rank ends with the same parameters. Speedup = samples/s
     with 2 processes / with 1. The 2-process runs also time all_reduce at a few sizes.

The model has the ranker's shape, not its design: an item embedding table (vocabulary x --dim),
a user table, the mean of --history item embeddings, an MLP and one logit per task (click, long
view, like) under BCE, in fp16 autocast on a GPU. Its embedding gradients are dense and
all-reduced every step: the large vocabulary's speedup includes ~256 MB of traffic per step, the
small one's is mostly the compute's. Batches are drawn on the device: a real run's speedup also
depends on its input pipeline.

The report is printed and written as JSON (--out). `ok` is false, with `problems`, when fewer
than two GPUs are visible, a GPU cannot run kernels, a launch fails or the ranks disagree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

TASKS = ("click", "long_view", "like")
WORLD_SIZES = (1, 2)
SEED = 20261211
# Per process and step; the CPU's are for a smoke run of the launches and the checks only.
GPU_DEFAULTS = {
    "vocabs": "1000000,50000",
    "users": 30_000,
    "batch": 4096,
    "steps": 100,
    "warmup": 20,
}
CPU_DEFAULTS = {"vocabs": "20000", "users": 1_000, "batch": 256, "steps": 5, "warmup": 2}
ALLREDUCE_MB = {"cuda": (1, 16, 256), "cpu": (1, 16)}

_ARCH = re.compile(r"^(sm|compute)_(\d+)([a-z]?)$")


def built_for(capability: tuple[int, int], arch_list: list[str]) -> bool:
    """Whether torch's CUDA architectures cover a GPU of this compute capability: a cubin of the
    same major version and an equal or lower minor one (sm_70 runs on a 7.5), or PTX of an equal
    or lower capability, which the driver compiles. Arch-specific code (sm_90a) runs only on its
    own capability."""
    major, minor = capability
    for arch in arch_list:
        m = _ARCH.match(arch)
        if m is None:
            continue
        kind, digits, suffix = m.groups()
        got = (int(digits[:-1]), int(digits[-1]))
        if suffix:
            if got == (major, minor):
                return True
        elif kind == "sm":
            if got[0] == major and got[1] <= minor:
                return True
        elif got <= (major, minor):
            return True
    return False


# --- 1. environment ------------------------------------------------------------------------


def _nccl_version() -> str | None:
    try:
        v = torch.cuda.nccl.version()
    except Exception:  # not built with NCCL, or no CUDA
        return None
    return ".".join(map(str, v)) if isinstance(v, tuple) else str(v)


def _bf16() -> bool | None:
    try:
        return torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:  # torch before the argument
        return torch.cuda.is_bf16_supported()
    except Exception:
        return None


def _backends() -> list[str]:
    if not dist.is_available():
        return []
    return [b for b, ok in (("nccl", dist.is_nccl_available()), ("gloo", dist.is_gloo_available())) if ok]  # fmt: skip


def _memory_gb() -> float | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) * 1024 / 1e9, 1)
    except OSError:
        pass
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        return None


def _disk_free_gb() -> dict[str, float]:
    out: dict[str, float] = {}
    for p in (os.getcwd(), "/kaggle/working", "/kaggle/temp", tempfile.gettempdir()):
        if os.path.isdir(p) and p not in out:
            out[p] = round(shutil.disk_usage(p).free / 1e9, 1)
    return out


def _run(cmd: list[str]) -> str | None:
    exe = shutil.which(cmd[0])
    if exe is None:
        return None
    try:
        p = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as e:
        return f"error: {e}"
    return p.stdout.strip() if p.returncode == 0 else f"error: {(p.stderr or p.stdout).strip()}"


def _nvidia_smi() -> list[dict] | None:
    keys = (
        "index,name,driver_version,memory.total,pcie.link.gen.max,pcie.link.gen.current,"
        "pcie.link.width.current"
    )
    out = _run(["nvidia-smi", f"--query-gpu={keys}", "--format=csv,noheader,nounits"])
    if out is None or out.startswith("error:"):
        return None if out is None else [{"error": out}]
    rows = [[v.strip() for v in line.split(",")] for line in out.splitlines()]
    return [dict(zip(keys.split(","), row, strict=False)) for row in rows]


def _kernels(index: int) -> dict:
    """A matmul and an fp16 autocast matmul on GPU `index`."""
    device = torch.device("cuda", index)
    try:
        a = torch.randn(512, 512, device=device)
        (a @ a).sum().item()
        with torch.autocast("cuda", dtype=torch.float16):
            half = a @ a
        torch.cuda.synchronize(device)
        return {"ok": True, "fp16_autocast": half.dtype == torch.float16}
    except RuntimeError as e:
        return {"ok": False, "error": str(e).strip().splitlines()[0][:300]}


_ENV_PREFIXES = ("NCCL_", "TORCH_NCCL_", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS")


def environment() -> dict:
    cuda = torch.cuda.is_available()
    arch = torch.cuda.get_arch_list() if cuda else []
    n = torch.cuda.device_count() if cuda else 0
    gpus = []
    for i in range(n):
        props = torch.cuda.get_device_properties(i)
        cap = (props.major, props.minor)
        gpus.append(
            {
                "index": i,
                "name": props.name,
                "capability": f"{cap[0]}.{cap[1]}",
                "memory_gb": round(props.total_memory / 1e9, 1),
                "built_for": built_for(cap, arch),
                "kernels": _kernels(i),
            }
        )
    peers = {f"{i}->{j}": torch.cuda.can_device_access_peer(i, j) for i in range(n) for j in range(n) if i != j}  # fmt: skip
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if cuda else None,
        "nccl": _nccl_version() if cuda else None,
        "arch_list": arch,
        "bf16": _bf16() if cuda else None,
        "backends": _backends(),
        "gpus": gpus,
        "peer_access": peers,
        "nvidia_smi": _nvidia_smi(),
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith(_ENV_PREFIXES)},
        "topology": _run(["nvidia-smi", "topo", "-m"]) if gpus else None,
        "cpus": os.cpu_count(),
        "memory_gb": _memory_gb(),
        "disk_free_gb": _disk_free_gb(),
    }


# --- 2. the model and one rank of a run ----------------------------------------------------


class ToyRanker(nn.Module):
    """Item and user embeddings, the mean of the history's item embeddings, an MLP, one logit
    per task."""

    def __init__(self, vocab: int, users: int, dim: int, hidden: int = 256):
        super().__init__()
        self.item = nn.Embedding(vocab, dim)
        self.user = nn.Embedding(users, dim)
        self.mlp = nn.Sequential(
            nn.Linear(4 * dim, 2 * hidden),
            nn.ReLU(),
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
        )
        self.heads = nn.Linear(hidden, len(TASKS))

    def forward(self, user: torch.Tensor, item: torch.Tensor, history: torch.Tensor):
        cand, hist = self.item(item), self.item(history).mean(dim=1)
        x = torch.cat([self.user(user), cand, hist, cand * hist], dim=1)
        return self.heads(self.mlp(x))


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _scaler(device: torch.device, enabled: bool):
    if hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler(device.type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)  # torch before 2.3


def param_digest(model: nn.Module) -> str:
    """SHA-256 of every parameter's bytes, in order."""
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def allreduce_times(device: torch.device, world: int, iters: int = 10) -> list[dict]:
    """all_reduce of fp32 buffers of a few sizes: the mean time, the algorithm bandwidth
    (bytes / time) and the bus bandwidth (x 2 (n - 1) / n, NCCL's convention)."""
    out = []
    for mb in ALLREDUCE_MB[device.type]:
        x = torch.zeros(mb * 2**20 // 4, device=device)
        for _ in range(3):
            dist.all_reduce(x)
        _sync(device)
        t0 = time.perf_counter()
        for _ in range(iters):
            dist.all_reduce(x)
        _sync(device)
        seconds = (time.perf_counter() - t0) / iters
        algbw = mb * 2**20 / seconds / 1e9
        out.append({"mb": mb, "ms": round(seconds * 1000, 3), "algbw_gbps": round(algbw, 2),
                    "busbw_gbps": round(algbw * 2 * (world - 1) / world, 2)})  # fmt: skip
    return out


def train(args, rank: int, world: int, device: torch.device) -> dict:
    """--warmup then --steps timed steps of the toy ranker under DDP; the run's numbers."""
    torch.manual_seed(args.seed)  # the same initial weights everywhere (DDP broadcasts rank 0's)
    model = ToyRanker(args.vocab, args.users, args.dim).to(device)
    ids = [device.index] if device.type == "cuda" else None
    ddp = nn.parallel.DistributedDataParallel(model, device_ids=ids)
    opt = torch.optim.Adam(ddp.parameters(), lr=1e-3)
    amp = device.type == "cuda" and not args.no_amp
    scaler = _scaler(device, amp)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed + 1 + rank)  # every rank its own batches, as a sampler would give
    bce = nn.BCEWithLogitsLoss()
    n = args.batch

    def step() -> torch.Tensor:
        user = torch.randint(args.users, (n,), generator=gen, device=device)
        item = torch.randint(args.vocab, (n,), generator=gen, device=device)
        hist = torch.randint(args.vocab, (n, args.history), generator=gen, device=device)
        y = (torch.rand(n, len(TASKS), generator=gen, device=device) < 0.3).float()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits = ddp(user, item, hist)
        loss = bce(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        return loss.detach()

    for _ in range(args.warmup):
        step()
    _sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    loss = torch.zeros(())
    t0 = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    _sync(device)
    seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None
    digests: list = [None] * world
    peaks: list = [None] * world
    dist.all_gather_object(digests, param_digest(model))
    dist.all_gather_object(peaks, peak)
    return {
        "world_size": world,
        "vocab": args.vocab,
        "backend": dist.get_backend(),
        "device": device.type,
        "amp": amp,
        "steps": args.steps,
        "batch_per_process": n,
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": round(seconds, 4),
        "seconds_per_step": round(seconds / args.steps, 5),
        "samples_per_second": round(world * n * args.steps / seconds, 1),
        "peak_memory_gb": [None if p is None else round(p, 3) for p in peaks],
        "final_loss": round(float(loss), 5),
        "ranks_identical": len(set(digests)) == 1,
        "param_sha256": digests[0],
        "allreduce": allreduce_times(device, world) if world > 1 else None,
    }


def worker(args) -> None:
    """One rank of a torchrun launch; rank 0 writes the run's numbers to --result."""
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    if args.cpu:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    else:
        local = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        dist.init_process_group("nccl")
    try:
        result = train(args, rank, world, device)
    finally:
        dist.destroy_process_group()
    if rank == 0:
        Path(args.result).write_text(json.dumps(result))


# --- 3. launches and the report ------------------------------------------------------------


def _passthrough(args, vocab: int) -> list[str]:
    out = ["--vocab", str(vocab)]
    for name in ("steps", "warmup", "batch", "users", "dim", "history", "seed"):
        out += [f"--{name}", str(getattr(args, name))]
    return out + (["--cpu"] if args.cpu else []) + (["--no-amp"] if args.no_amp else [])


_ERROR_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception)\b")


def error_line(output: str) -> str | None:
    """The last exception line of a failed launch's output (a worker's, not torchrun's
    ChildFailedError summary), else its last line that is not a rule of = or -."""
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    for line in reversed(lines):
        if _ERROR_LINE.match(line) and "ChildFailedError" not in line:
            return line[:300]
    rest = [line for line in lines if line.strip("=-")]
    return rest[-1][:300] if rest else None


def launch(processes: int, vocab: int, args, script: Path) -> dict:
    """One torchrun launch of `processes` ranks on this machine; its numbers or its error."""
    with tempfile.TemporaryDirectory() as tmp:
        result = Path(tmp) / "result.json"
        # One node, so the rendezvous is on the loopback: without --local_addr torchrun
        # advertises socket.getfqdn(), which on macOS can be ::1's reverse name that nothing
        # resolves, and the workers wait for the store until the launch times out.
        cmd = [
            sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc_per_node={processes}", "--local_addr=127.0.0.1", str(script),
            "--worker", "--result", str(result), *_passthrough(args, vocab),
        ]  # fmt: skip
        # NCCL's warnings land in the output kept for a failed launch.
        env = {**os.environ, "NCCL_DEBUG": os.environ.get("NCCL_DEBUG", "WARN")}
        t0 = time.monotonic()
        p = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
        )
        try:
            out, _ = p.communicate(timeout=args.timeout)
            error = None if p.returncode == 0 and result.exists() else error_line(out)
        except subprocess.TimeoutExpired:
            p.terminate()  # torchrun stops its workers (their own sessions) on SIGTERM
            try:
                out, _ = p.communicate(timeout=60)
            except subprocess.TimeoutExpired:
                p.kill()
                out, _ = p.communicate()
            error = f"no result in {args.timeout} s"
        wall = round(time.monotonic() - t0, 1)
        if error is not None or not result.exists():
            return {"world_size": processes, "vocab": vocab, "ok": False,
                    "returncode": p.returncode, "wall_seconds": wall,
                    "error": error or f"exit status {p.returncode}", "output": out[-4000:]}  # fmt: skip
        return {"ok": True, "wall_seconds": wall, **json.loads(result.read_text())}


def summarize(env: dict, runs: list[dict], cpu: bool) -> dict:
    """ok, problems, notes and each vocabulary's speedup of 2 processes over 1."""
    problems, notes = [], []
    if not cpu:
        if len(env["gpus"]) < 2:
            problems.append(f"{len(env['gpus'])} GPU(s) visible; the check needs 2")
        for g in env["gpus"]:
            what = f"GPU {g['index']} ({g['name']}, capability {g['capability']})"
            if not g["kernels"]["ok"]:
                problems.append(f"{what}: {g['kernels']['error']}")
            elif not g["built_for"]:
                notes.append(f"{what} is not in torch's arch list, yet its kernels ran")
    for r in runs:
        what = f"{r['world_size']} process(es), vocabulary {r['vocab']:,}"
        if not r["ok"]:
            problems.append(f"{what}: {r['error']}")
        elif not r["ranks_identical"]:
            problems.append(f"{what}: the ranks ended with different weights")
    rate = {(r["vocab"], r["world_size"]): r["samples_per_second"] for r in runs if r["ok"]}
    speedup = {}
    for vocab in dict.fromkeys(r["vocab"] for r in runs):
        if (vocab, 1) in rate and (vocab, 2) in rate:
            speedup[str(vocab)] = round(rate[vocab, 2] / rate[vocab, 1], 3)
    return {"ok": not problems, "problems": problems, "notes": notes, "speedup": speedup}


def report_lines(report: dict) -> list[str]:
    env = report["environment"]
    lines = [
        f"python {env['python']}  torch {env['torch']}  CUDA {env['cuda']}  cuDNN {env['cudnn']}"
        f"  NCCL {env['nccl']}  backends {','.join(env['backends']) or '-'}",
        f"CPUs {env['cpus']}  memory {env['memory_gb']} GB  free disk {env['disk_free_gb']}",
    ]
    smi = env["nvidia_smi"] or []
    if smi and "driver_version" in smi[0]:
        g = smi[0]
        lines.append(f"driver {g['driver_version']}  PCIe gen {g.get('pcie.link.gen.current')} (max {g.get('pcie.link.gen.max')}) x{g.get('pcie.link.width.current')}  peer access {env['peer_access']}")  # fmt: skip
    for g in env["gpus"]:
        k = g["kernels"]
        state = ("kernels ok, fp16 ok" if k.get("fp16_autocast") else "kernels ok") if k["ok"] else "KERNELS FAIL"  # fmt: skip
        lines.append(f"GPU {g['index']}: {g['name']}, capability {g['capability']}, {g['memory_gb']} GB, {state}")  # fmt: skip
    if env["arch_list"]:
        lines.append(f"arch list: {' '.join(env['arch_list'])}  (bf16 native: {env['bf16']})")
    for r in report["runs"]:
        what = f"{r['world_size']} process(es), vocabulary {r['vocab']:,}"
        if not r["ok"]:
            lines.append(f"{what}: FAILED")
            continue
        peak = " / ".join("-" if p is None else f"{p:.2f}" for p in r["peak_memory_gb"])
        same = "ranks identical" if r["ranks_identical"] else "RANKS DIFFER"
        lines.append(
            f"{what}: {r['samples_per_second']:,.0f} samples/s, "
            f"{r['seconds_per_step'] * 1000:.1f} ms/step, peak {peak} GB, {same}"
        )
        if r.get("allreduce"):
            parts = ", ".join(f"{a['mb']} MB {a['ms']:.1f} ms ({a['busbw_gbps']:.1f} GB/s)" for a in r["allreduce"])  # fmt: skip
            lines.append(f"  all_reduce: {parts}")
    for vocab, s in report["speedup"].items():
        lines.append(f"speedup at vocabulary {int(vocab):,}: {s:.2f} ({s / 2:.0%} of linear)")
    lines += [f"problem   {p}" for p in report["problems"]]
    lines += [f"note      {n}" for n in report["notes"]]
    lines.append("ok" if report["ok"] else "NOT OK")
    return lines


def parse(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", default="ddp_check.json", help="the JSON report")
    p.add_argument("--cpu", action="store_true", help="gloo on the CPU: a smoke run")
    p.add_argument("--vocabs", help="item vocabularies, comma-separated (GPU: 1000000,50000)")
    p.add_argument("--steps", type=int, help="timed steps")
    p.add_argument("--warmup", type=int, help="untimed steps first")
    p.add_argument("--batch", type=int, help="samples per process and step")
    p.add_argument("--users", type=int, help="user embedding rows")
    p.add_argument("--dim", type=int, default=64)
    p.add_argument("--history", type=int, default=50, help="history items per sample")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--no-amp", action="store_true", help="fp32 on the GPU (default: fp16 autocast)")
    p.add_argument("--timeout", type=int, default=300, help="seconds per launch")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--vocab", type=int, help=argparse.SUPPRESS)
    p.add_argument("--result", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    for name, value in (CPU_DEFAULTS if args.cpu else GPU_DEFAULTS).items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    args.vocabs = [int(v) for v in str(args.vocabs).split(",") if v.strip()]
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse(argv)
    if args.worker:
        worker(args)
        return 0
    env = environment()
    runs = []
    for vocab in args.vocabs:
        for n in WORLD_SIZES:
            if not args.cpu and len(env["gpus"]) < n:
                runs.append({"world_size": n, "vocab": vocab, "ok": False,
                             "error": f"needs {n} GPU(s), {len(env['gpus'])} visible"})  # fmt: skip
                continue
            print(
                f"run       {n} process(es), vocabulary {vocab:,}, {args.steps} steps", flush=True
            )
            runs.append(launch(n, vocab, args, Path(__file__).resolve()))
    report = {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "args": {k: v for k, v in vars(args).items() if k not in ("worker", "vocab", "result")},
        "environment": env,
        "runs": runs,
        **summarize(env, runs, args.cpu),
    }
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print("\n".join(report_lines(report)))
    print(f"wrote     {Path(args.out).resolve()}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
