"""KuaiRand-27K's training data for the two-GPU machine (design §24.3): stage 3's Encoder
(`train.Encoder`), fitted and applied a date file at a time to the Spark samples
(`spark_samples`), written as arrays the trainer memory-maps with numpy alone.

`make kuairand-pack KUAIRAND=27K` writes artifacts/deep_ranker/pack/<version>/:

  <set>/cats.npy     (n, fields) int16    Encoder.rows' cats: 1 + the code's place among train's
  <set>/num.npy      (n, numeric) float32 its num: train's standardization, NaN -> 0, flags
  <set>/user.npy     (n,) int32           its user (0 = not in train), video (1 = outside the
  <set>/video.npy    (n,) int32           vocabulary)
  <set>/uid.npy      (n,) int32           user ids: the click sequences and the evaluation's users
  <set>/day.npy      (n,) int16           features.days
  <set>/y.npy        (n, labels) int8
  clicks_key.npy     (clicks,) int64      features.Clicks: user << DAY_BITS | day, in time order
  clicks_video.npy   (clicks,) int32      the clicked video's index (Encoder.video_index)
  clicks_tag.npy     (clicks,) int16      its tag's index (Encoder.video_tag)
  meta.json          model.Sizes, the vocabulary, the standardization, rows, each array's shape,
                     dtype, bytes and SHA-256

`--zip` also writes <version>.zip next to it: the upload to the training machine (design §19,
2026-12-11: packed on the Mac, zipped, unpacked and checked against meta.json there).

The same values as Encoder.rows and Encoder.batch (ml/tests/test_deep_ranker_pack.py), except
that the standardization's means and scales are summed a file at a time and can differ from
numpy's in the last bits (num within one float32 step).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from ml import paths
from ml.deep_ranker import features as ft
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import split as sp
from ml.deep_ranker import train as tr

OUT = paths.ARTIFACTS / "deep_ranker" / "pack"
ROWS = ("cats", "num", "user", "video", "uid", "day", "y")  # train.Rows' fields


def _files(samples: Path, name: str) -> list[Path]:
    return sorted((samples / name).glob("*.parquet"))


def _numeric(t) -> np.ndarray:
    return np.stack([t[c].to_numpy(zero_copy_only=False).astype(np.float64) for c in ft.NUMERIC], 1)  # fmt: skip


class Encoding:
    """train.Encoder's vocabularies and standardization, fitted a file at a time."""

    def __init__(self, samples: Path, prepared: Path, split: sp.Split, min_count: int = tr.MIN_VIDEO_COUNT):  # fmt: skip
        train = _files(samples, "train")
        k = len(ft.NUMERIC)
        self.codes = [np.empty(0, np.int64) for _ in ft.CATEGORICAL]
        self.users = np.empty(0, np.int64)
        count, total, nan = np.zeros(k), np.zeros(k), np.zeros(k, bool)
        for f in train:  # bl.LRDesign's nanmean, then (below) its nanstd: two passes
            t = pq.read_table(f, columns=["user_id", *ft.CATEGORICAL, *ft.NUMERIC])
            for i, c in enumerate(ft.CATEGORICAL):
                v = np.unique(t[c].to_numpy())
                self.codes[i] = np.union1d(self.codes[i], v[v >= 0])
            self.users = np.union1d(self.users, t["user_id"].to_numpy())
            x = _numeric(t)
            ok = ~np.isnan(x)
            count, total, nan = count + ok.sum(0), total + np.where(ok, x, 0).sum(0), nan | ~ok.all(0)  # fmt: skip
        self.mean = total / count
        squares = np.zeros(k)
        for f in train:
            x = _numeric(pq.read_table(f, columns=list(ft.NUMERIC))) - self.mean
            squares += np.where(np.isnan(x), 0, x * x).sum(0)
        scale = np.sqrt(squares / count)
        self.scale = np.where(scale > 0, scale, 1.0)
        self.flags = np.flatnonzero(nan)

        # features.Clicks over the split's standard log, and each video's exposures before the
        # valid days (Encoder's vocabulary)
        valid_from = split.ranges()["valid"][0]
        cols, seen = {c: [] for c in ("user_id", "video_id", "day", "time_ms")}, []
        for f in sp.files(prepared, "standard", split.first, split.last):
            t = pq.read_table(f, columns=["user_id", "video_id", "date", "time_ms", "is_click"])
            date = t["date"].to_numpy()
            click = t["is_click"].to_numpy() == 1
            for c in ("user_id", "video_id", "time_ms"):
                cols[c].append(t[c].to_numpy()[click])
            cols["day"].append(ft.days(date)[click])
            if int(f.stem) < valid_from:
                seen.append(np.unique(t["video_id"].to_numpy(), return_counts=True))
        user, video, day, ms = (np.concatenate(cols[c]) for c in ("user_id", "video_id", "day", "time_ms"))  # fmt: skip
        videos = pq.read_table(samples / "videos.parquet", columns=["video_id", "tag"])
        table_ids = videos["video_id"].to_numpy()
        n = int(max(table_ids.max(), video.max())) + 1
        ids = np.concatenate([u for u, _ in seen])
        exposures = np.bincount(ids, weights=np.concatenate([c for _, c in seen]), minlength=n)[:n]  # fmt: skip
        vocab = np.flatnonzero(exposures >= min_count)
        self.video_index = np.ones(n, np.int32)  # 1 = outside the vocabulary, 0 = padding
        self.video_index[vocab] = np.arange(2, len(vocab) + 2)
        self.video_tag = np.zeros(n, np.int32)
        self.video_tag[table_ids] = tr._index(self.codes[tr.TAG], videos["tag"].to_numpy())
        order = np.lexsort((ms, day, user))
        self.click_key = (user[order].astype(np.int64) << ft.DAY_BITS) | day[order]
        self.click_video = video[order]
        self.min_count, self.vocab = min_count, len(vocab)
        self.cats_dtype = np.int16 if max(len(c) for c in self.codes) < np.iinfo(np.int16).max else np.int32  # fmt: skip

    def sizes(self) -> dict:
        """model.Sizes' fields, as train.Encoder sets them."""
        return {
            "fields": [len(c) + 1 for c in self.codes],
            "users": len(self.users) + 1,
            "videos": self.vocab + 2,
            "tags": len(self.codes[tr.TAG]) + 1,
            "numeric": len(ft.NUMERIC) + len(self.flags),
        }

    def rows(self, t) -> dict[str, np.ndarray]:
        """Encoder.rows of one samples file (a pyarrow table)."""
        x = (_numeric(t) - self.mean) / self.scale
        missing = np.isnan(x)
        flags = missing[:, self.flags]
        x[missing] = 0.0
        v = t["video_id"].to_numpy()
        known = v < len(self.video_index)
        return {
            "cats": np.stack(
                [
                    tr._index(c, t[f].to_numpy())
                    for f, c in zip(ft.CATEGORICAL, self.codes, strict=True)
                ],
                1,
            ).astype(self.cats_dtype),  # fmt: skip
            "num": np.hstack([x, flags]).astype(np.float32),
            "user": tr._index(self.users, t["user_id"].to_numpy()),
            "video": np.where(known, self.video_index[np.where(known, v, 0)], 1).astype(np.int32),
            "uid": t["user_id"].to_numpy().astype(np.int32),
            "day": ft.days(t["date"].to_numpy()).astype(np.int16),
            "y": np.stack([t[c].to_numpy() for c in kr.LABELS], 1).astype(np.int8),
        }


def run(version: str, prepared_root: Path = paths.KUAIRAND_PREPARED, out_root: Path = OUT, split: sp.Split | None = None) -> dict:  # fmt: skip
    t0 = time.monotonic()
    split = split or sp.Split()
    prepared = prepared_root / kr.VERSIONS[version].directory
    samples = prepared / "samples"
    if not (samples / "samples.json").exists():
        raise SystemExit(f"{samples} is missing: run `make kuairand-samples KUAIRAND={version}`")
    info = json.loads((samples / "samples.json").read_text())
    enc = Encoding(samples, prepared, split)
    print(f"encoding  {enc.vocab:,} videos in the vocabulary, {len(enc.click_key):,} clicks ({time.monotonic() - t0:.0f} s)", flush=True)  # fmt: skip
    out, stage = out_root / version, out_root / f".{version}.partial"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True)
    arrays = {}
    for name in tr.SETS:
        n = info["rows"][name]
        (stage / name).mkdir()
        mm, at = {}, 0
        for f in _files(samples, name):
            r = enc.rows(pq.read_table(f))
            for k, v in r.items():
                if k not in mm:
                    path = stage / name / f"{k}.npy"
                    mm[k] = np.lib.format.open_memmap(path, "w+", v.dtype, (n, *v.shape[1:]))
                mm[k][at : at + len(v)] = v
            at += len(r["y"])
        if at != n:
            raise SystemExit(f"{name}: {at} rows written, samples.json says {n}")
        for k, m in mm.items():
            m.flush()
            arrays[f"{name}/{k}.npy"] = {"shape": list(m.shape), "dtype": str(m.dtype)}
        del mm
        print(f"packed    {name}: {n:,} rows ({time.monotonic() - t0:.0f} s)", flush=True)
    clicks = {
        "clicks_key.npy": enc.click_key,
        "clicks_video.npy": enc.video_index[enc.click_video],
        "clicks_tag.npy": enc.video_tag[enc.click_video].astype(np.int16),
    }
    for k, v in clicks.items():
        np.save(stage / k, v)
        arrays[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
    for k in arrays:
        with open(stage / k, "rb") as f:
            arrays[k] |= {"bytes": (stage / k).stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}  # fmt: skip
    meta = {
        "version": version,
        "split": split.ranges(),
        "rows": {name: info["rows"][name] for name in tr.SETS},
        "sizes": enc.sizes(),
        "vocabulary": {
            "min_video_count": enc.min_count,
            "videos": enc.vocab,
            "ids": len(enc.video_index),
        },
        "standardization": {
            "numeric": list(ft.NUMERIC),
            "mean": enc.mean.tolist(),
            "scale": enc.scale.tolist(),
            "flags": [ft.NUMERIC[i] for i in enc.flags],
        },
        "categorical": list(ft.CATEGORICAL),
        "codes": [len(c) for c in enc.codes],
        "tag_field": tr.TAG,
        "labels": list(kr.LABELS),
        "seq_len": ft.SEQ_LEN,
        "day_bits": ft.DAY_BITS,
        "arrays": arrays,
        "bytes": sum(a["bytes"] for a in arrays.values()),
        "seconds": round(time.monotonic() - t0, 1),
    }
    (stage / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    if out.exists():
        shutil.rmtree(out)
    stage.rename(out)
    print(f"wrote     {out} ({meta['bytes'] / 1e9:.1f} GB)")
    return meta


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="27K")
    p.add_argument("--zip", action="store_true", help="also write <version>.zip, the upload")
    args = p.parse_args(argv)
    run(args.version)
    if args.zip:
        t0 = time.monotonic()
        z = shutil.make_archive(str(OUT / args.version), "zip", OUT, args.version)
        print(
            f"wrote     {z} ({Path(z).stat().st_size / 1e9:.1f} GB, {time.monotonic() - t0:.0f} s)"
        )


if __name__ == "__main__":
    main()
