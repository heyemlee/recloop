"""Stage 4's trainer (design §24.3, §24.5): stage 3's fit (`ml.deep_ranker.train.fit`) of one
configuration on the packed arrays (`ml.deep_ranker.pack`), with DistributedDataParallel over
the training machine's GPUs (two T4s on Kaggle) and that machine's own torch.

numpy, torch, the standard library and `ml.deep_ranker.model` only: the Kaggle notebook
(`ml.deep_ranker.kaggle`) writes this file and model.py into an `ml.deep_ranker` package of their
own, so it runs there exactly as here.

  unpack  the pack under --find (its zip, or its unpacked files) put under --to and checked: every
          array's size and SHA-256 against meta.json
  bench   --steps training steps of --batch rows per process (random rows of train), after
          --warmup steps, --repeats times: samples per second over all processes, the time spent
          gathering batches from the arrays, peak memory -> --out (JSON)
  train   train.fit with --settings (written from train.py by ml.deep_ranker.kaggle): batches of
          settings["batch"] rows over all processes, each taking an equal share (np.array_split)
          with its loss scaled so that DDP's average of the gradients is the batch's mean; the
          valid log loss summed over the processes' shares; then the best check's predictions of
          every set but train -> --out: <set>.npy ((n, tasks) float32, the pack's row order),
          model.pt (state_dict), train.json

    torchrun --standalone --local_addr=127.0.0.1 --nproc_per_node=2 \\
        -m ml.deep_ranker.ddp_train train --pack /tmp/pack/27K --settings settings.json --out out

With one process (no DDP) on the CPU, `train` gives train.fit's model bit for bit
(ml/tests/test_deep_ranker_ddp_train.py).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from ml.deep_ranker import model as md

ROWS = ("cats", "num", "user", "video", "uid", "day", "y")  # pack.ROWS
EPS = float(np.finfo(np.float64).eps)  # metrics.EPS


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _is_pack(meta: Path) -> bool:
    try:
        return {"arrays", "sizes"} <= set(json.loads(meta.read_text()))
    except (OSError, ValueError):
        return False


def _found(find: Path, name: str) -> list[Path]:
    """Files called `name` under `find`, through symlinked directories too (a mounted dataset may
    be one; pathlib's ** does not enter them)."""
    return sorted(Path(f) for f in glob.glob(f"{glob.escape(str(find))}/**/{name}", recursive=True))


def _zipped_pack(path: Path) -> bool:
    with zipfile.ZipFile(path) as z:
        return any(n.endswith("/meta.json") for n in z.namelist())


def unpack(find: Path, to: Path) -> Path:
    """The one pack under `find` (pack.py's zip, or its files) as `to`/<version>, every array
    checked against meta.json; that directory."""
    metas = [m for m in _found(find, "meta.json") if _is_pack(m)]
    zips = [] if metas else [z for z in _found(find, "*.zip") if _zipped_pack(z)]
    if len(metas) + len(zips) != 1:  # unpacked files win over a zip next to them
        raise SystemExit(f"{find}: expected one pack, found {[str(p) for p in metas + zips]}")
    t0 = time.monotonic()
    to.mkdir(parents=True, exist_ok=True)
    if zips:  # its entries are <version>/...
        with zipfile.ZipFile(zips[0]) as z:
            z.extractall(to)
        (root,) = {m.parent for m in to.glob("*/meta.json") if _is_pack(m)}
    else:
        root = to / json.loads(metas[0].read_text())["version"]
        shutil.copytree(metas[0].parent, root, dirs_exist_ok=True)
    print(f"unpacked  {zips[0] if zips else metas[0].parent} -> {root} ({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip
    meta = json.loads((root / "meta.json").read_text())
    bad = [k for k, a in meta["arrays"].items() if (root / k).stat().st_size != a["bytes"] or _sha256(root / k) != a["sha256"]]  # fmt: skip
    if bad:
        raise SystemExit(f"{root}: size or SHA-256 differs from meta.json: {bad}")
    print(f"checked   {len(meta['arrays'])} arrays, {meta['bytes'] / 1e9:.1f} GB: sizes and SHA-256 as in meta.json ({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip
    return root


class Pack:
    """The packed sets, memory-mapped (processes on one machine share the page cache); the click
    sequences on the device."""

    def __init__(self, root: Path, device: torch.device):
        self.root, self.device = Path(root), device
        self.meta = m = json.loads((self.root / "meta.json").read_text())
        s = m["sizes"]
        self.sizes = md.Sizes(fields=tuple(s["fields"]), users=s["users"], videos=s["videos"], tags=s["tags"], numeric=s["numeric"])  # fmt: skip
        self.labels, self.tag, self.length, self.day_bits = m["labels"], m["tag_field"], m["seq_len"], m["day_bits"]  # fmt: skip
        self.sets = {name: {k: np.load(self.root / name / f"{k}.npy", mmap_mode="r") for k in ROWS} for name in m["rows"]}  # fmt: skip
        self.keys = torch.from_numpy(np.load(self.root / "clicks_key.npy")).to(device)
        self.seq_video = torch.from_numpy(np.load(self.root / "clicks_video.npy").astype(np.int32)).to(device)  # fmt: skip
        self.seq_tag = torch.from_numpy(np.load(self.root / "clicks_tag.npy").astype(np.int32)).to(device)  # fmt: skip

    def rows(self, name: str) -> int:
        return len(self.sets[name]["y"])

    def warm(self, *names: str) -> float:
        """Touch the sets' arrays once, in order, through their maps: random rows of pages not
        yet mapped into this process cost a page fault each (and a disk read outside the page
        cache): ~470 ms of 4,096 rows at 27K's size against a few ms once mapped. The seconds."""
        t0 = time.monotonic()
        for name in names:
            for a in self.sets[name].values():
                step = max(1, (64 << 20) // max(1, a[:1].nbytes))
                for s in range(0, len(a), step):
                    a[s : s + step].max()
        return round(time.monotonic() - t0, 1)

    def host(self, name: str, i: np.ndarray) -> dict[str, np.ndarray]:
        """Rows i of a set from the arrays, as train.Rows holds them."""
        r = self.sets[name]
        return {
            "cats": r["cats"][i].astype(np.int32),
            "num": r["num"][i],
            "user": r["user"][i],
            "video": r["video"][i],
            "uid": r["uid"][i].astype(np.int64),
            "day": r["day"][i].astype(np.int64),
        }

    def batch(self, h: dict[str, np.ndarray], attention: bool) -> dict[str, torch.Tensor]:
        """train.Encoder.batch: features.Clicks.before on the device."""
        t = {k: torch.from_numpy(v).to(self.device) for k, v in h.items()}
        b = {k: t[k] for k in ("cats", "num", "user", "video")}
        if attention:
            uid, day = t["uid"], t["day"]
            end = torch.searchsorted(self.keys, (uid << self.day_bits) | day)
            start = torch.searchsorted(self.keys, uid << self.day_bits)
            idx = end[:, None] - self.length + torch.arange(self.length, device=self.device)
            ok = idx >= start[:, None]
            j = torch.where(ok, idx, 0)
            b["tag"] = t["cats"][:, self.tag]
            b["seq_video"] = torch.where(ok, self.seq_video[j], 0)
            b["seq_tag"] = torch.where(ok, self.seq_tag[j], 0)
        return b

    def y(self, name: str, i, cols: list[int]) -> np.ndarray:
        return self.sets[name]["y"][i][:, cols].astype(np.float32)


def config(s: dict) -> md.Config:
    return md.Config(tuple(s["tasks"]), cross=s["cross"], attention=s["attention"], mmoe=s["mmoe"])


def _share(n: int, world: int, rank: int) -> tuple[int, int]:
    """np.array_split(range(n), world)[rank] as (start, stop)."""
    q, r = divmod(n, world)
    lo = rank * q + min(rank, r)
    return lo, lo + q + (rank < r)


def _sum(x: np.ndarray, world: int, device: torch.device) -> np.ndarray:
    if world == 1:
        return x
    t = torch.from_numpy(np.asarray(x, np.float64)).to(device)
    dist.all_reduce(t)
    return t.cpu().numpy()


@torch.no_grad()
def predict(model: md.Ranker, pack: Pack, name: str, eval_batch: int, world: int = 1, rank: int = 0) -> tuple[int, int, np.ndarray]:  # fmt: skip
    """train.predict of this process's share of a set: (start, stop, probabilities)."""
    lo, hi = _share(pack.rows(name), world, rank)
    model.eval()
    out = []
    for s in range(lo, hi, eval_batch):
        i = np.arange(s, min(s + eval_batch, hi))
        out.append(torch.sigmoid(model(pack.batch(pack.host(name, i), model.cfg.attention))).cpu())
    return (
        lo,
        hi,
        torch.cat(out).numpy() if out else np.zeros((0, len(model.cfg.tasks)), np.float32),
    )


def _logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:  # metrics._logloss_rows
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def valid_loss(model, pack: Pack, cols: list[int], weights, s: dict, world: int, rank: int) -> float:  # fmt: skip
    """train.fit's check: the tasks' valid log losses (metrics.logloss), weighted and summed."""
    lo, hi, p = predict(model, pack, "valid", s["eval_batch"], world, rank)
    y = pack.sets["valid"]["y"][lo:hi]
    sums = np.array([_logloss_rows(y[:, c].astype(np.float64), p[:, j].astype(np.float64)).sum() for j, c in enumerate(cols)])  # fmt: skip
    sums = _sum(sums, world, pack.device)
    n = pack.rows("valid")
    return sum(wt * (float(sums[j]) / n) for j, wt in enumerate(weights))


def _wrap(model, world: int, device: torch.device):
    if world == 1:
        return model
    ids = [device.index] if device.type == "cuda" else None
    return DistributedDataParallel(model, device_ids=ids)  # its one buffer: 28 offsets


def _past(deadline: float, world: int, device: torch.device) -> bool:
    """Whether any process is past the deadline: every process gets the same answer."""
    return bool(_sum(np.array([float(time.monotonic() > deadline)]), world, device)[0] > 0)


def fit(pack: Pack, s: dict, world: int = 1, rank: int = 0, say=print, hours: float | None = None) -> tuple[md.Ranker, dict]:  # fmt: skip
    """train.fit on the pack's train and valid sets; after `hours` of training (checked at the
    checks and every 256 steps) it checks once more and stops there (a session's time limit)."""
    device, cfg, weights = pack.device, config(s), tuple(s["weights"])
    torch.manual_seed(s["seed"])
    rng = np.random.default_rng(s["seed"])
    model = md.Ranker(cfg, pack.sizes).to(device)
    net = _wrap(model, world, device)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=s["lr_decay"], patience=0)
    cols = [pack.labels.index(t) for t in cfg.tasks]
    w = torch.tensor(weights, device=device)
    n, batch = pack.rows("train"), s["batch"]
    steps = -(-n // batch)
    ends = {round(steps * (c + 1) / s["checks_per_epoch"]) for c in range(s["checks_per_epoch"])}
    best, best_at, state, checks = np.inf, 0, None, []
    t0, total, rows, check_seconds = time.monotonic(), torch.zeros((), device=device), 0, 0.0
    deadline = None if hours is None else t0 + hours * 3600
    for epoch in range(s["max_epochs"]):
        order = rng.permutation(n)
        for k in range(steps):
            net.train()
            i = order[k * batch : (k + 1) * batch]
            part = np.array_split(i, world)[rank]
            y = torch.from_numpy(pack.y("train", part, cols)).to(device)
            logits = net(pack.batch(pack.host("train", part), cfg.attention))
            bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
            # DDP averages the processes' gradients: each share's mean, scaled by its size, makes
            # that average the batch's mean (the factor is 1 when the shares are equal)
            loss = (bce.mean(0) * w).sum() * (world * len(part) / len(i)) if len(part) else (bce.sum(0) * w).sum()  # fmt: skip
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, rows = total + loss.detach() * len(i) / world, rows + len(i)
            over = deadline is not None and (k + 1 in ends or k % 256 == 255) and _past(deadline, world, device)  # fmt: skip
            if k + 1 not in ends and not over:
                continue
            t1 = time.monotonic()
            v = valid_loss(model, pack, cols, weights, s, world, rank)
            check_seconds += time.monotonic() - t1
            train_loss = float(_sum(np.array([float(total)]), world, device)[0]) / rows
            checks.append({"epoch": round(epoch + (k + 1) / steps, 2), "train_loss": train_loss, "valid_loss": v, "seconds": round(time.monotonic() - t0, 1)})  # fmt: skip
            total, rows = torch.zeros((), device=device), 0
            sched.step(v)
            say(f"{s['name']:16} seed {s['seed']} epoch {checks[-1]['epoch']:4.2f}: train {train_loss:.5f}, valid {v:.5f} ({checks[-1]['seconds']:.0f} s)")  # fmt: skip
            if v < best:
                best, best_at = v, len(checks) - 1
                state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            elif len(checks) - 1 - best_at >= s["patience"]:
                model.load_state_dict(state)
                return model, _log(checks, best_at, t0, check_seconds, "patience")
            if over:
                model.load_state_dict(state)
                return model, _log(checks, best_at, t0, check_seconds, "time")
    model.load_state_dict(state)
    return model, _log(checks, best_at, t0, check_seconds, "epochs")


def _log(checks: list[dict], best_at: int, t0: float, check_seconds: float, stopped: str) -> dict:
    return {"best_epoch": checks[best_at]["epoch"], "checks": checks, "stopped": stopped, "seconds": round(time.monotonic() - t0, 1), "check_seconds": round(check_seconds, 1)}  # fmt: skip


def _params_sha256(model) -> str:
    h = hashlib.sha256()
    for _, t in sorted(model.state_dict().items()):
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def _gather(x, world: int) -> list:
    if world == 1:
        return [x]
    out = [None] * world
    dist.all_gather_object(out, x)
    return out


def environment(device: torch.device) -> dict:
    env = {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__, "device": device.type, "cpus": os.cpu_count()}  # fmt: skip
    if device.type == "cuda":
        env |= {
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "nccl": ".".join(map(str, np.atleast_1d(torch.cuda.nccl.version()))),
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
        try:  # the driver: torch does not report it
            q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)  # fmt: skip
            env["driver"] = q.stdout.split()[0] if q.returncode == 0 and q.stdout.split() else None
        except (OSError, subprocess.SubprocessError):
            env["driver"] = None
    return env


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench(pack: Pack, s: dict, batch: int, steps: int, warmup: int, repeats: int, world: int = 1, rank: int = 0) -> dict:  # fmt: skip
    """Training steps of `batch` random train rows per process: their throughput."""
    device, cfg = pack.device, config(s)
    torch.manual_seed(s["seed"])
    rng = np.random.default_rng([s["seed"], rank])
    model = md.Ranker(cfg, pack.sizes).to(device)
    net = _wrap(model, world, device)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    cols = [pack.labels.index(t) for t in cfg.tasks]
    w = torch.tensor(s["weights"], device=device)
    n = pack.rows("train")

    def step() -> float:
        t = time.perf_counter()
        i = rng.integers(0, n, batch)
        h, y = pack.host("train", i), pack.y("train", i, cols)
        gathered = time.perf_counter() - t
        logits = net(pack.batch(h, cfg.attention))
        loss = (F.binary_cross_entropy_with_logits(logits, torch.from_numpy(y).to(device), reduction="none").mean(0) * w).sum()  # fmt: skip
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        return gathered

    for _ in range(warmup):
        step()
    windows = []
    for _ in range(repeats):
        if world > 1:
            dist.barrier()
        _sync(device)
        t0, gathered = time.perf_counter(), 0.0
        for _ in range(steps):
            gathered += step()
        _sync(device)
        dt = time.perf_counter() - t0
        windows.append({"seconds": round(dt, 4), "samples_per_second": round(steps * batch * world / dt, 1), "gather_seconds_per_step": round(gathered / steps, 5)})  # fmt: skip
    peak = (
        round(torch.cuda.max_memory_allocated(device) / 1e9, 3) if device.type == "cuda" else None
    )
    hashes = _gather(_params_sha256(model), world)
    return {
        "world_size": world,
        "batch_per_process": batch,
        "global_batch": batch * world,
        "steps": steps,
        "warmup": warmup,
        "windows": windows,
        "samples_per_second": statistics.median(x["samples_per_second"] for x in windows),
        "seconds_per_step": round(statistics.median(x["seconds"] for x in windows) / steps, 5),
        "parameters": sum(p.numel() for p in model.parameters()),
        "gradient_mb": round(sum(p.numel() for p in model.parameters()) * 4 / 1e6, 1),
        "peak_memory_gb": _gather(peak, world),
        "ranks_identical": len(set(hashes)) == 1,
    }


def _start(device_arg: str | None) -> tuple[int, int, torch.device]:
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    if device_arg == "cuda" or (device_arg is None and torch.cuda.is_available()):
        torch.cuda.set_device(local)
        device, backend = torch.device("cuda", local), "nccl"
    else:
        device, backend = torch.device(device_arg or "cpu"), "gloo"
    if world > 1:
        dist.init_process_group(backend)
    return world, rank, device


def _write(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("--find", type=Path, default=Path("/kaggle/input"))
    u.add_argument("--to", type=Path, default=Path("/tmp/pack"))
    for name in ("bench", "train"):
        c = sub.add_parser(name)
        c.add_argument("--pack", type=Path, required=True)
        c.add_argument("--settings", type=Path, required=True)
        c.add_argument("--out", type=Path, required=True)
        c.add_argument("--device", choices=("cuda", "cpu", "mps"))
    sub.choices["train"].add_argument("--hours", type=float, help="training time limit")
    b = sub.choices["bench"]
    b.add_argument("--batch", type=int, default=4096, help="rows per process")
    b.add_argument("--steps", type=int, default=300)
    b.add_argument("--warmup", type=int, default=30)
    b.add_argument("--repeats", type=int, default=3)
    args = p.parse_args(argv)
    if args.cmd == "unpack":
        unpack(args.find, args.to)
        return

    world, rank, device = _start(args.device)
    s = json.loads(args.settings.read_text())
    t0 = time.monotonic()
    pack = Pack(args.pack, device)
    loaded = round(time.monotonic() - t0, 1)
    warmed = pack.warm("train")  # valid is read in order at each check: cheap even from disk
    say = (lambda msg: print(msg, flush=True)) if rank == 0 else (lambda msg: None)
    say(f"loaded    {args.pack} in {loaded} s, mapped train in {warmed} s")
    head = {"version": pack.meta["version"], "settings": s, "environment": environment(device), "pack_seconds": loaded, "warm_seconds": warmed}  # fmt: skip
    if args.cmd == "bench":
        r = bench(pack, s, args.batch, args.steps, args.warmup, args.repeats, world, rank)
        say(f"bench     {world} x {args.batch}: {r['samples_per_second']:,.0f} samples/s, {r['seconds_per_step'] * 1e3:.1f} ms a step, gathering {statistics.median(x['gather_seconds_per_step'] for x in r['windows']) * 1e3:.1f} ms; ranks identical {r['ranks_identical']}")  # fmt: skip
        if rank == 0:
            _write(args.out, head | r)
    else:
        model, log = fit(pack, s, world, rank, say, args.hours)
        args.out.mkdir(parents=True, exist_ok=True)
        t1 = time.monotonic()
        for name in pack.sets:
            if name != "train":
                np.save(args.out / f"{name}.{rank}.npy", predict(model, pack, name, s["eval_batch"], world, rank)[2])  # fmt: skip
        hashes = _gather(_params_sha256(model), world)
        if world > 1:
            dist.barrier()
        if rank == 0:
            rows = {}
            for name in pack.sets:
                if name != "train":
                    parts = [args.out / f"{name}.{r}.npy" for r in range(world)]
                    np.save(args.out / f"{name}.npy", np.concatenate([np.load(q) for q in parts]))
                    for q in parts:
                        q.unlink()
                    rows[name] = pack.rows(name)
            torch.save(model.state_dict(), args.out / "model.pt")
            out = head | {"world_size": world, "hours": args.hours, **log, "predict_seconds": round(time.monotonic() - t1, 1), "rows": rows, "sizes": pack.meta["sizes"], "ranks_identical": len(set(hashes)) == 1}  # fmt: skip
            _write(args.out / "train.json", out)
            say(f"wrote     {args.out}: best check at epoch {log['best_epoch']}, ranks identical {out['ranks_identical']}")  # fmt: skip
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    sys.exit(main())
