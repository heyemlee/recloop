"""Stage 4's results (design §24.3, §24.5): the two-GPU MMoE run on Kaggle against the LightGBM
reference, with the benches' throughput; MMoE exported to ONNX with this checkout's torch.

Inputs: artifacts/deep_ranker/kaggle/<version>/ (the notebook's /kaggle/working/out, downloaded:
bench_<GPUs>x<rows per GPU>.json, and train/ with train.json, model.pt and each set's
predictions), the pack (pack.py: the labels, users, days and the network's inputs) and the
reference (reference.py). MMoE is calibrated as stage 3 calibrates it (Platt on valid; on
random_valid too for random_test) and paired with the reference on test and random_test
(metrics.evaluate). Its state is exported to ONNX (opset 18, a dynamic batch) and run with
onnxruntime on every row of random_valid and random_test: the logits must be within TOLERANCE of
PyTorch's, and PyTorch's probabilities within TOLERANCE of the downloaded ones (model.pt is the
model that made them).

`make kuairand-scale KUAIRAND=27K` -> artifacts/deep_ranker/scale/<version>/ (eval.json,
ranker.onnx) -> docs/results/deep_ranker_scale.md; `make kuairand-scale-report` re-renders it,
with the ONNX model's inference latency when `make kuairand-latency` has run (latency.json).
"""

from __future__ import annotations

import argparse
import json
import re
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from scipy.special import expit

from ml import paths
from ml.deep_ranker import baselines as bl
from ml.deep_ranker import ddp_train as dt
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import metrics as mt
from ml.deep_ranker import model as md
from ml.deep_ranker import pack as pk
from ml.deep_ranker import reference as rf
from ml.deep_ranker import train as tr

OUT = paths.ARTIFACTS / "deep_ranker" / "scale"
KAGGLE = paths.ARTIFACTS / "deep_ranker" / "kaggle"
REPORT = paths.RESULTS / "deep_ranker_scale.md"
TOLERANCE = 1e-4  # ml.bundle.build.ONNX_TOLERANCE
CHECKED = ("random_valid", "random_test")  # every row: ONNX against PyTorch
INPUTS = ("cats", "num", "user", "video", "tag", "seq_video", "seq_tag")  # Pack.batch's tensors
SETS = ("valid", "random_valid", *tr.EVAL_SETS)
TASKS = tr.TASKS


class Positional(torch.nn.Module):
    """The ranker with its batch's tensors as positional inputs, in INPUTS' order."""

    def __init__(self, ranker: md.Ranker):
        super().__init__()
        self.ranker = ranker

    def forward(self, cats, num, user, video, tag, seq_video, seq_tag):
        return self.ranker(dict(zip(INPUTS, (cats, num, user, video, tag, seq_video, seq_tag), strict=True)))  # fmt: skip


def export(model: md.Ranker, example: dict[str, torch.Tensor], path: Path) -> None:
    batch = torch.export.Dim("batch", min=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            Positional(model.eval()),
            tuple(example[k] for k in INPUTS),
            str(path),
            input_names=list(INPUTS),
            output_names=["logits"],
            dynamic_shapes=tuple({0: batch} for _ in INPUTS),
            opset_version=18,
            dynamo=True,
            external_data=False,
            verbose=False,
        )


@torch.no_grad()
def check(model: md.Ranker, pack: dt.Pack, path: Path, downloaded: dict[str, np.ndarray], batch: int = tr.EVAL_BATCH) -> dict:  # fmt: skip
    """Every row of CHECKED through ONNX and PyTorch: the largest |difference| of the logits,
    and of PyTorch's probabilities to the downloaded ones."""
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    model.eval()
    out = {}
    for name in CHECKED:
        onnx = downloaded_diff = 0.0
        n = pack.rows(name)
        for s in range(0, n, batch):
            i = np.arange(s, min(s + batch, n))
            b = pack.batch(pack.host(name, i), attention=True)
            want = model(b).numpy()
            got = sess.run(None, {k: b[k].numpy() for k in INPUTS})[0]
            onnx = max(onnx, float(np.abs(got - want).max()))
            downloaded_diff = max(downloaded_diff, float(np.abs(expit(want) - downloaded[name][i]).max()))  # fmt: skip
        out[name] = {"rows": n, "onnx_logits": onnx, "pytorch_vs_downloaded": downloaded_diff}
    return out


def kaggle_driver(run_dir: Path) -> str | None:
    """The driver version nvidia-smi printed in the notebook's log, if it was downloaded."""
    for f in sorted(run_dir.glob("*.log")) + sorted(run_dir.glob("*.ipynb")):
        if m := re.search(r"Driver Version: ([0-9.]+)", f.read_text(errors="replace")):
            return m.group(1)
    return None


def run(
    version: str,
    kaggle_root: Path = KAGGLE,
    pack_root: Path = pk.OUT,
    reference_root: Path = rf.OUT,
    out_root: Path = OUT,
    report_path: Path = REPORT,
) -> dict:
    t0 = time.monotonic()
    k, ref = kaggle_root / version, reference_root / version
    for need, how in (
        (pack_root / version / "meta.json", f"run `make kuairand-pack KUAIRAND={version}`"),
        (k / "train" / "train.json", f"download the notebook's out/ into {k}"),
        (ref / "reference.json", f"run `make kuairand-reference KUAIRAND={version}`"),
    ):
        if not need.exists():
            raise SystemExit(f"{need} is missing: {how}")
    if not list(k.glob("bench_*.json")):
        raise SystemExit(f"no bench_*.json in {k}: download the notebook's out/ into it")
    log = json.loads((k / "train" / "train.json").read_text())
    if not log["environment"].get("driver") and (driver := kaggle_driver(k)):
        log["environment"]["driver"] = (
            driver  # a run before train.json carried it: nvidia-smi's output in the log
        )
    pack = dt.Pack(pack_root / version, torch.device("cpu"))
    if log["sizes"] != pack.meta["sizes"] or log["settings"]["tasks"] != list(TASKS):
        raise SystemExit(f"{k}: trained on another pack or other tasks than {pack.root}")
    mmoe = {s: np.load(k / "train" / f"{s}.npy") for s in SETS}
    lgbm = {s: np.load(ref / f"{s}.npy") for s in SETS}
    for s in SETS:
        if not len(mmoe[s]) == len(lgbm[s]) == pack.rows(s):
            raise SystemExit(f"{s}: {len(mmoe[s]):,} downloaded and {len(lgbm[s]):,} reference predictions for {pack.rows(s):,} rows")  # fmt: skip

    model = md.Ranker(dt.config(log["settings"]), pack.sizes)
    model.load_state_dict(torch.load(k / "train" / "model.pt", map_location="cpu", weights_only=True))  # fmt: skip
    out = out_root / version
    out.mkdir(parents=True, exist_ok=True)
    export(model, pack.batch(pack.host("random_test", np.arange(8)), attention=True), out / "ranker.onnx")  # fmt: skip
    checked = check(model, pack, out / "ranker.onnx", mmoe)
    worst = max(v["onnx_logits"] for v in checked.values())
    if worst > TOLERANCE:
        raise SystemExit(f"ONNX differs from PyTorch: max |diff| {worst:.2e}")
    off = max(v["pytorch_vs_downloaded"] for v in checked.values())
    if off > TOLERANCE:
        raise SystemExit(f"{k / 'train' / 'model.pt'} does not give the downloaded predictions: max |diff| {off:.2e}")  # fmt: skip
    print(f"onnx      max |diff| to PyTorch {worst:.1e}; PyTorch to the downloaded predictions {off:.1e}", flush=True)  # fmt: skip

    y = {s: np.asarray(pack.sets[s]["y"]) for s in pack.sets}
    cal = {
        t: {c: tr.platt(y[c][:, j], mmoe[c][:, j]) for c in ("valid", "random_valid")}
        for j, t in enumerate(TASKS)
    }
    results = {}
    for s in tr.EVAL_SETS:
        users, days = np.asarray(pack.sets[s]["uid"]), np.asarray(pack.sets[s]["day"])
        sources = ("valid", "random_valid") if s == "random_test" else ("valid",)
        results[s] = {}
        for j, t in enumerate(TASKS):
            p = {bl.REFERENCE: lgbm[s][:, j], tr.FINAL: mmoe[s][:, j]}
            for c in sources:
                p[f"platt_{c}"] = tr.calibrate(p[tr.FINAL], cal[t][c])
            pairs = [(tr.FINAL, bl.REFERENCE), *((f"platt_{c}", tr.FINAL) for c in sources)]
            results[s][t] = mt.evaluate(y[s][:, j], users, days, p, pairs)
            print(f"evaluated {s} {t} ({time.monotonic() - t0:.0f} s)", flush=True)

    report = {
        "version": version,
        "split": pack.meta["split"],
        "rows": {s: len(v) for s, v in y.items()},
        "rates": {s: dict(zip(TASKS, map(float, v.mean(0)), strict=True)) for s, v in y.items()},
        "in_vocabulary": {s: float((np.asarray(pack.sets[s]["video"]) > 1).mean()) for s in y},
        "vocabulary": pack.meta["vocabulary"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "train": log,
        "bench": [json.loads(f.read_text()) for f in sorted(k.glob("bench_*.json"))],
        "reference": json.loads((ref / "reference.json").read_text()),
        "onnx": {
            "file": "ranker.onnx",
            "bytes": (out / "ranker.onnx").stat().st_size,
            "opset": 18,
            "torch": torch.__version__,
            "onnxruntime": ort.__version__,
            "tolerance": TOLERANCE,
            "sets": checked,
        },  # fmt: skip
        "calibration": cal,
        "results": results,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (out / "eval.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote     {out / 'eval.json'}")
    write_report(out_root, report_path)
    return report


# --- the report ----------------------------------------------------------------------------

NAMES = {bl.REFERENCE: "LightGBM (a tenth of train)", tr.FINAL: "MMoE"}
STOPPED = {"patience": "(patience)", "epochs": "(the epoch limit)", "time": "(the time limit)"}
SPAN = {"train": "train", "valid": "valid", "random_valid": "valid", "test": "test", "random_test": "test"}  # fmt: skip


def _bench(e: dict) -> list[str]:
    b = {(x["world_size"], x["batch_per_process"]): x for x in e["bench"]}
    lines = [
        "| GPUs | Rows per GPU | Global batch | Samples/s | ms per step | Reading rows, ms per step | Peak memory per GPU | Speedup over 1 GPU |",  # fmt: skip
        "|---|---|---|---|---|---|---|---|",
    ]
    for w, n in sorted(b, key=lambda key: (key[1], key[0])):
        x, one = b[w, n], b.get((1, n))
        speedup = f"{x['samples_per_second'] / one['samples_per_second']:.2f}×" if one else ""
        reading = np.median([v["gather_seconds_per_step"] for v in x["windows"]]) * 1e3
        memory = ", ".join(f"{m:.2f} GB" for m in x["peak_memory_gb"] if m is not None)
        lines.append(
            f"| {w} | {n:,} | {x['global_batch']:,} | {x['samples_per_second']:,.0f} | "
            f"{x['seconds_per_step'] * 1e3:.1f} | {reading:.1f} | {memory} | {speedup} |"
        )
    batch = e["train"]["settings"]["batch"]
    one, two = b.get((1, batch)), b.get((2, batch // 2))
    if one and two:
        lines += [
            "",
            f"At the training's global batch of {batch:,}, two GPUs with {batch // 2:,} rows "
            f"each give {two['samples_per_second']:,.0f} samples/s against one GPU's "
            f"{one['samples_per_second']:,.0f} with {batch:,}: a speedup of "
            f"{two['samples_per_second'] / one['samples_per_second']:.2f}×.",
        ]
    return lines


def _compare(res: dict) -> list[str]:
    ms = res["models"]
    lines = [tr._metric_row("Model", list(bl.METRIC_NAMES.values())), "|---|" + "---|" * len(bl.METRIC_NAMES)]  # fmt: skip
    for m in (bl.REFERENCE, tr.FINAL):
        lines.append(tr._metric_row(NAMES[m], [bl._value(ms[m][k], k) for k in bl.METRIC_NAMES]))
    d = ms[tr.FINAL][f"minus_{bl.REFERENCE}"]
    lines.append(tr._metric_row("MMoE − LightGBM", [bl._diff(d[k], k) for k in bl.METRIC_NAMES]))
    return lines


def _version_section(e: dict) -> list[str]:
    t, ref, onnx, voc = e["train"], e["reference"], e["onnx"], e["vocabulary"]
    st, env, b0 = t["settings"], t["environment"], e["bench"][0]
    lines = [
        f"## KuaiRand-{e['version']}",
        "",
        "| Set | Days | Exposures | Click | Long view | Like | Video in the vocabulary |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, part in SPAN.items():
        lo, hi = e["split"][part]
        what = "random exposures" if name.startswith("random") else "standard exposures"
        lines.append(
            f"| {name} ({what}) | {bl._day(lo)} .. {bl._day(hi)} | {e['rows'][name]:,} | "
            + " | ".join(f"{e['rates'][name][x]:.1%}" for x in TASKS)
            + f" | {e['in_vocabulary'][name]:.1%} |"
        )
    epochs = t["checks"][-1]["epoch"]
    best = min(c["valid_loss"] for c in t["checks"])
    lines += [
        "",
        f"The vocabulary: {voc['videos']:,} of the {voc['ids']:,} videos, those with at least "
        f"{voc['min_video_count']} standard exposures before the valid days, have an embedding "
        "of their own; the others share one, as in stage 3 (design §19). The network is stage "
        "3's last step (cross layers, target attention, MMoE; the three labels with equal loss "
        f"weights; `deep_ranker_ablation.md`): {e['parameters']:,} parameters, one seed "
        f"({st['seed']}).",
        "",
        "### Throughput",
        "",
        f"Kaggle, {' + '.join(env.get('gpus', [env['device']]))}; "
        + ", ".join(
            f"{k} {env[k]}" for k in ("driver", "torch", "cuda", "nccl", "python") if env.get(k)
        )
        + f", {env['cpus']} CPUs. Training steps on random train rows (`ddp_train.py bench`): "
        f"the median of {len(b0['windows'])} windows of {b0['steps']} steps after "
        f"{b0['warmup']} warm-up steps; with two GPUs, samples/s counts both and DDP "
        "all-reduces the gradients every step.",
        "",
        *_bench(e),
        "",
        "### Training",
        "",
        f"{t['world_size']} GPUs, a global batch of {st['batch']:,} ({st['batch'] // t['world_size']:,} "
        f"per GPU), otherwise stage 3's settings: Adam at {st['lr']:g}, the valid log loss checked "
        f"{st['checks_per_epoch']} times an epoch, the learning rate times {st['lr_decay']:g} after "
        f"a check without a better one, stopping after {st['patience']} such checks or "
        f"{st['max_epochs']} epochs. {len(t['checks'])} checks; the best ({best:.5f}, the weighted "
        f"sum) at epoch {t['best_epoch']:g}, stopped at {epochs:g} {STOPPED.get(t.get('stopped'), '')}; "
        f"{t['seconds'] / 3600:.2f} h, "
        f"of which {t['check_seconds'] / 60:.0f} min checks, so "
        f"{epochs * e['rows']['train'] / (t['seconds'] - t['check_seconds']):,.0f} training "
        f"samples/s; the evaluation sets' predictions in {t['predict_seconds'] / 60:.1f} min. The "
        f"two processes ended with the same parameters: {t['ranks_identical']}.",
        "",
        "### Against LightGBM",
        "",
        f"LightGBM with stage 2's settings, early stopping on the whole valid set, fit on "
        f"{ref['sample']['rows']:,} of the {ref['sample']['of']:,} train rows "
        f"({ref['sample']['rows'] / ref['sample']['of']:.1%}: those whose splitmix64 of the day "
        f"and the position in the day's file is below {ref['sample']['rate']:g} × 2^64). The fit "
        f"took {ref['seconds'] / 60:.0f} min on one thread (ml's LightGBM has no OpenMP); the whole "
        f"train set would take about {ref['seconds'] / ref['sample']['rate'] / 3600:.0f} h at that "
        "rate and more memory than the Mac has (design §19). Rounds: "
        + ", ".join(f"{tr.SHORT[x]} {ref['settings'][x]['rounds']}" for x in TASKS)
        + ". Differences are paired.",
    ]
    for x in TASKS:
        lines += ["", f"#### {bl.LABEL_NAMES[x]}"]
        for s, title in tr.EVAL_SETS.items():
            res = e["results"][s][x]
            lines += ["", tr._set_line(title, res, (bl.REFERENCE, tr.FINAL), NAMES.get), "", *_compare(res)]  # fmt: skip
    cal = e["calibration"]
    lines += [
        "",
        "### Calibration",
        "",
        "As in stage 3: MMoE's scores through Platt scaling fit on the valid days' standard "
        "exposures (both test sets) or their random exposures (the random test).",
        "",
        "| Label | Valid: a, b | Random valid: a, b |",
        "|---|---|---|",
    ]
    for x in TASKS:
        v, rv = cal[x]["valid"], cal[x]["random_valid"]
        lines.append(f"| {bl.LABEL_NAMES[x]} | {v['a']:.3f}, {v['b']:+.3f} | {rv['a']:.3f}, {rv['b']:+.3f} |")  # fmt: skip
    for s, title in tr.EVAL_SETS.items():
        lines += ["", f"{title}:", "", *tr._calibration(e, s)]
    lines += [
        "",
        "### ONNX",
        "",
        f"The downloaded parameters exported with this checkout's torch ({onnx['torch']}) to "
        f"ONNX opset {onnx['opset']} with a dynamic batch ({onnx['bytes'] / 1e6:.0f} MB), run with "
        f"onnxruntime {onnx['onnxruntime']} on the CPU on every row of the random sets; the "
        f"tolerance is the bundle's, {onnx['tolerance']:g}.",
        "",
        "| Set | Rows | ONNX − PyTorch, logits, max abs | PyTorch (CPU) − Kaggle (GPU), probabilities, max abs |",  # fmt: skip
        "|---|---|---|---|",
    ]
    for s, v in onnx["sets"].items():
        lines.append(f"| {s} | {v['rows']:,} | {v['onnx_logits']:.1e} | {v['pytorch_vs_downloaded']:.1e} |")  # fmt: skip
    if "latency" in e:
        lines += ["", *_latency_section(e["latency"])]
    return lines


def _latency_section(lat: dict) -> list[str]:
    """ml.deep_ranker.latency's latency.json."""
    m, q = lat["machine"], lat["quiet"]
    if q is None:
        quiet = "**The machine's load was not checked.**"
    elif not q["quiet_start"]:
        quiet = "**The machine was not quiet at the start.**"
    elif q.get("containers_ok"):
        running = q["attempts"][-1]["start"]["containers"] or []
        quiet = (
            f"The run started at a 1-minute load below 2 with {len(running)} Docker containers "
            "running (named in latency.json): not the empty machine the other cost runs wait for."
        )
    else:
        quiet = "The run started on a quiet machine (no Docker container, 1-minute load below 2)"
        quiet += "; a container ran meanwhile." if q["disturbed"] else "."
    lines = [
        "### Inference latency",
        "",
        f"`ranker.onnx` with onnxruntime {lat['onnxruntime']} on the CPU ({m['chip']}, "
        f"{m['memory_gib']:g} GiB), one call after another, each on other rows of {lat['set']} "
        f"({lat['runs']} timed calls after {lat['warmup']} warm-up calls per row; the inputs "
        "prepared before timing). 300 rows is what the store's Rank scores per request; 2 threads "
        f"are the bench model server's CPUs. {quiet}",
        "",
        "| Intra-op threads | Rows per call | P50 (ms) | P90 (ms) | P99 (ms) | Rows / s |",
        "|---|---|---|---|---|---|",
    ]
    for r in lat["rows"]:
        lines.append(f"| {r['threads']} | {r['batch']:,} | {r['p50_ms']:.2f} | {r['p90_ms']:.2f} | {r['p99_ms']:.2f} | {r['rows_per_s']:,.0f} |")  # fmt: skip
    return lines


def render(evals: list[dict]) -> str:
    lines = [
        "# Deep multi-task ranker at scale: KuaiRand-27K on two GPUs",
        "",
        "<!-- Generated by `make kuairand-scale` (ml/deep_ranker/scale.py). Do not edit by hand. -->",  # fmt: skip
        "",
        "Stage 4 of design §24.5: stage 3's final network trained with PyTorch DDP on two T4s "
        "(Kaggle) on KuaiRand-27K, against LightGBM with stage 2's settings. The rows come from "
        "the Spark jobs (`ml/deep_ranker/spark_job.py`, `spark_samples.py`), which give stage "
        "1's and stage 2's rows exactly on synthetic data, Pure and 1K; the trainer "
        "(`ml/deep_ranker/ddp_train.py`) gives stage 3's fit bit for bit in one process. "
        "Metrics as in stages 2 and 3 (`ml/deep_ranker/metrics.py`): 95% intervals resample "
        "users (B = 1000), lower is better for log loss and ECE, ECE has no interval. One seed: "
        "the intervals cover the sampling of users, not the training (stage 3's spread across "
        "seeds is the guide to how far a re-run moves a number).",
    ]
    for e in evals:
        lines += ["", *_version_section(e)]
    return "\n".join(lines) + "\n"


def write_report(out: Path = OUT, report: Path = REPORT) -> None:
    evals = [json.loads((out / v / "eval.json").read_text()) for v in kr.VERSIONS if (out / v / "eval.json").exists()]  # fmt: skip
    for e in evals:
        if (lat := out / e["version"] / "latency.json").exists():
            e["latency"] = json.loads(lat.read_text())
    if not evals:
        raise SystemExit(f"no eval.json under {out}: run `make kuairand-scale` first")
    report.write_text(render(evals))
    print(f"report    {report}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="27K", choices=list(kr.VERSIONS))
    ap.add_argument("--report", action="store_true", help="only re-render the report")
    a = ap.parse_args(argv)
    if a.report:
        write_report()
    else:
        run(a.version)


if __name__ == "__main__":
    main()
