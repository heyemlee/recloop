"""Offline inference latency of the KuaiRand ranker (design §24.5, stage 5): the ONNX model that
`make kuairand-scale` exported and checked row by row (artifacts/deep_ranker/scale/<version>/
ranker.onnx), run with onnxruntime on the CPU one batch after another, each batch other rows of
random_test (pack.py's arrays, prepared before the clock starts), at a few batch sizes and
intra-op thread counts. 300 rows is what the store's Rank scores per request; 2 threads are the
bench model server's CPUs.

The measurement waits for a quiet machine (ml.eval.machine.measure_quietly: no Docker container,
1-minute load below 2; --containers-ok: the load only, the running containers recorded) ->
artifacts/deep_ranker/scale/<version>/latency.json, a section of docs/results/deep_ranker_scale.md
(`make kuairand-scale-report` re-renders it).

`make kuairand-latency KUAIRAND=27K [KUAIRAND_LATENCY_FLAGS=--containers-ok]`
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from ml.deep_ranker import ddp_train as dt
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import pack as pk
from ml.deep_ranker import scale as sc
from ml.eval import machine

BATCHES = (1, 50, 300, 1000)
THREADS = (1, 2)
WARMUP, RUNS = 20, 200
SEED = 20261212
SET = "random_test"


def measure(
    onnx: Path, pack: dt.Pack, batches, threads, runs: int, warmup: int, seed: int
) -> list[dict]:
    """Per (threads, batch): milliseconds of `runs` session.run calls after `warmup` ones."""
    rng = np.random.default_rng(seed)
    n = pack.rows(SET)
    feeds = {}
    for b in batches:
        feeds[b] = []
        for _ in range(warmup + runs):
            x = pack.batch(pack.host(SET, np.sort(rng.choice(n, size=b, replace=False))), attention=True)  # fmt: skip
            feeds[b].append({k: x[k].numpy() for k in sc.INPUTS})
    out = []
    for t in threads:
        so = ort.SessionOptions()
        so.intra_op_num_threads, so.inter_op_num_threads = t, 1
        sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
        for b in batches:
            ms = []
            for f in feeds[b]:
                t0 = time.perf_counter()
                sess.run(None, f)
                ms.append((time.perf_counter() - t0) * 1e3)
            ms = np.asarray(ms[warmup:])
            p50, p90, p99 = np.percentile(ms, [50, 90, 99])
            out.append(
                {
                    "threads": t,
                    "batch": b,
                    "p50_ms": float(p50),
                    "p90_ms": float(p90),
                    "p99_ms": float(p99),
                    "mean_ms": float(ms.mean()),
                    "rows_per_s": float(b * len(ms) / (ms.sum() / 1e3)),
                }
            )
    return out


def run(
    version: str,
    pack_root: Path = pk.OUT,
    out_root: Path = sc.OUT,
    quiet: bool = True,
    containers_ok: bool = False,
    report_path: Path = sc.REPORT,
) -> dict:
    out = out_root / version
    onnx = out / "ranker.onnx"
    if not onnx.exists():
        raise SystemExit(f"{onnx} is missing: run `make kuairand-scale KUAIRAND={version}`")
    pack = dt.Pack(pack_root / version, torch.device("cpu"))

    def go():
        return measure(onnx, pack, BATCHES, THREADS, RUNS, WARMUP, SEED)

    if quiet:
        rows, record = machine.measure_quietly(go, containers_ok=containers_ok)
    else:
        rows, record = go(), None
    res = {
        "version": version,
        "set": SET,
        "warmup": WARMUP,
        "runs": RUNS,
        "seed": SEED,
        "onnxruntime": ort.__version__,
        "machine": machine.info(),
        "quiet": record,
        "rows": rows,
    }
    (out / "latency.json").write_text(json.dumps(res, indent=2) + "\n")
    for r in rows:
        print(f"latency   {r['threads']} thread(s), {r['batch']:>5,} rows: P50 {r['p50_ms']:.2f} ms, P99 {r['p99_ms']:.2f} ms")  # fmt: skip
    sc.write_report(out_root, report_path)
    return res


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="27K", choices=list(kr.VERSIONS))
    ap.add_argument("--containers-ok", action="store_true", help="measure with containers running")
    a = ap.parse_args(argv)
    run(a.version, containers_ok=a.containers_ok)


if __name__ == "__main__":
    main()
