"""Stage 4's reference (design §24.5; §19, 2026-12-11): stage 2's LightGBM (baselines.LGB_PARAMS,
rounds by early stopping on valid's log loss), one model per label, fit on a fixed share
(--rate, 0.1) of a version's train rows, read from the Spark samples (spark_samples); valid in
full for the early stopping. The ml environment's LightGBM runs on one thread (deterministic), so
27K's 130 million train rows in full would take days.

A train row is kept when splitmix64 of its place (its date file's day and its position in that
file) is below rate x 2^64: the same rows whatever reads them, about rate of each day.

`make kuairand-reference KUAIRAND=27K` -> artifacts/deep_ranker/reference/<version>/: <set>.npy
((n, labels) float64, the samples' row order, which is the pack's) for valid, test, random_valid
and random_test, and reference.json (the sample, each label's rounds and valid log loss).
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ml import paths
from ml.deep_ranker import baselines as bl
from ml.deep_ranker import features as ft
from ml.deep_ranker import kuairand as kr

OUT = paths.ARTIFACTS / "deep_ranker" / "reference"
RATE = 0.1
SETS = ("valid", "test", "random_valid", "random_test")
FEATURES = (*ft.CATEGORICAL, *ft.NUMERIC)  # baselines.lgb_matrix's columns


def splitmix64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def kept(day: int, n: int, rate: float) -> np.ndarray:
    """Which of a date file's n rows the sample keeps."""
    if rate >= 1:
        return np.ones(n, bool)
    place = (np.uint64(day) << np.uint64(32)) | np.arange(n, dtype=np.uint64)
    return splitmix64(place) < np.uint64(int(rate * 2**64))


def _read(path: Path, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    t = pq.read_table(path, columns=[*FEATURES, *kr.LABELS])
    x = np.stack([t[c].to_numpy().astype(np.float32) for c in FEATURES], 1)
    y = np.stack([t[c].to_numpy() for c in kr.LABELS], 1)
    return (x, y) if keep is None else (x[keep], y[keep])


def run(version: str, rate: float = RATE, prepared_root: Path = paths.KUAIRAND_PREPARED, out_root: Path = OUT) -> dict:  # fmt: skip
    import lightgbm as lgb

    t0 = time.monotonic()
    samples = prepared_root / kr.VERSIONS[version].directory / "samples"
    if not (samples / "samples.json").exists():
        raise SystemExit(f"{samples} is missing: run `make kuairand-samples KUAIRAND={version}`")
    files = {s: sorted((samples / s).glob("*.parquet")) for s in ("train", *SETS)}
    parts, of = [], 0
    for f in files["train"]:
        n = pq.read_metadata(f).num_rows
        parts.append(_read(f, kept(int(f.stem), n, rate)))
        of += n
    x, y = (np.concatenate(a) for a in zip(*parts, strict=True))
    del parts
    vx, vy = (np.concatenate(a) for a in zip(*map(_read, files["valid"]), strict=True))
    print(f"sample    {len(y):,} of {of:,} train rows ({len(y) / of:.2%}); valid {len(vy):,} ({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip

    # built (binned) inside the first lgb.train, with LGB_PARAMS, as stage 2 builds them
    train = lgb.Dataset(x, y[:, 0], feature_name=list(FEATURES), categorical_feature=list(ft.CATEGORICAL))  # fmt: skip
    valid = lgb.Dataset(vx, vy[:, 0], reference=train)
    out, stage = out_root / version, out_root / f".{version}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    preds = {s: np.zeros((sum(pq.read_metadata(f).num_rows for f in files[s]), len(kr.LABELS))) for s in SETS}  # fmt: skip
    settings = {}
    for j, label in enumerate(kr.LABELS):
        t1 = time.monotonic()
        train.set_label(y[:, j])  # the bins do not depend on the label: stage 2's model
        valid.set_label(vy[:, j])
        booster = lgb.train(
            bl.LGB_PARAMS | {"metric": "binary_logloss"},
            train,
            num_boost_round=bl.MAX_ROUNDS,
            valid_sets=[valid],
            callbacks=[lgb.early_stopping(bl.EARLY_STOPPING, verbose=False)],
        )
        rounds = booster.best_iteration
        ll = float(booster.best_score["valid_0"]["binary_logloss"])
        preds["valid"][:, j] = booster.predict(vx, num_iteration=rounds)
        for s in SETS[1:]:
            at = 0
            for f in files[s]:
                p = booster.predict(_read(f)[0], num_iteration=rounds)
                preds[s][at : at + len(p), j] = p
                at += len(p)
        settings[label] = {"rounds": rounds, "valid_logloss": ll, "seconds": round(time.monotonic() - t1, 1)}  # fmt: skip
        print(f"lgbm      {label}: {rounds} rounds, valid log loss {ll:.5f} ({settings[label]['seconds']:.0f} s)", flush=True)  # fmt: skip
    for s, p in preds.items():
        np.save(stage / f"{s}.npy", p)
    report = {
        "version": version,
        "sample": {
            "rate": rate,
            "rows": int(len(y)),
            "of": of,
            "rule": "splitmix64((day << 32) | position in the day's file) < rate x 2^64",
        },  # fmt: skip
        "lgb_params": bl.LGB_PARAMS,
        "max_rounds": bl.MAX_ROUNDS,
        "early_stopping": bl.EARLY_STOPPING,
        "settings": settings,
        "rows": {s: len(p) for s, p in preds.items()},
        "seconds": round(time.monotonic() - t0, 1),
    }
    (stage / "reference.json").write_text(json.dumps(report, indent=1) + "\n")
    if out.exists():
        shutil.rmtree(out)
    stage.rename(out)
    print(f"wrote     {out}")
    return report


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="27K")
    p.add_argument("--rate", type=float, default=RATE)
    args = p.parse_args(argv)
    run(args.version, args.rate)


if __name__ == "__main__":
    main()
