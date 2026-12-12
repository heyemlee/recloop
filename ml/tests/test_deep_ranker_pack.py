"""The packed arrays of the two-GPU machine (ml.deep_ranker.pack) against stage 3's Encoder on the
same synthetic data. The samples are written from features.py, the layout spark_samples writes
(test_kuairand_spark checks the two agree)."""

from __future__ import annotations

import hashlib
import json

import numpy as np

from ml.deep_ranker import baselines, pack, prepare, train
from ml.deep_ranker import features as ft
from ml.deep_ranker import split as sp
from ml.tests.test_kuairand_prepare import _raw, write_problems


def write_samples(prepared, split: sp.Split) -> None:
    """spark_samples' files from features.py: a frame per set and date, the tables, the rows."""
    tab, hist = ft.tables(prepared), ft.history(prepared, split)
    out, r, rows = prepared / "samples", split.ranges(), {}
    for name, (log, part) in train.SETS.items():
        df = ft.frame(prepared, log, *r[part], tab, hist)
        (out / name).mkdir(parents=True)
        for d, g in df.groupby("date", sort=True):
            g.to_parquet(out / name / f"{d}.parquet", index=False)
        rows[name] = len(df)
    tab.users.reset_index().to_parquet(out / "users.parquet", index=False)
    tab.videos.reset_index().to_parquet(out / "videos.parquet", index=False)
    (out / "samples.json").write_text(json.dumps({"rows": rows}))


def test_pack_gives_the_encoders_rows_and_clicks(tmp_path):
    raw, src = _raw(tmp_path)
    write_problems(src)
    prepare.run("1K", raw, tmp_path / "out")
    prepared, split = tmp_path / "out" / "KuaiRand-1K", sp.Split()
    write_samples(prepared, split)
    meta = pack.run("1K", tmp_path / "out", tmp_path / "pack", split)

    frames, tab, hist = baselines.parts(prepared, split, train.SETS)
    enc = train.Encoder(frames["train"], tab, hist, split.ranges()["valid"][0])
    s = enc.sizes
    assert meta["sizes"] == {"fields": list(s.fields), "users": s.users, "videos": s.videos, "tags": s.tags, "numeric": s.numeric}  # fmt: skip
    out = tmp_path / "pack" / "1K"
    steps = 0
    for name, df in frames.items():
        want = enc.rows(df)
        got = {k: np.load(out / name / f"{k}.npy") for k in pack.ROWS}
        for k in ("cats", "user", "video", "uid", "day", "y"):
            np.testing.assert_array_equal(got[k], getattr(want, k), err_msg=f"{name}.{k}")
        a, b = want.num, got["num"]
        apart = np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64))
        assert (apart <= 1).all(), name  # sums in another order: the last bit
        steps += int((apart == 1).sum())
        assert meta["rows"][name] == len(df)
    print(f"num values one float32 step apart: {steps}")
    np.testing.assert_array_equal(np.load(out / "clicks_key.npy"), enc.clicks.keys)
    np.testing.assert_array_equal(np.load(out / "clicks_video.npy"), enc.video_index[enc.clicks.videos])  # fmt: skip
    np.testing.assert_array_equal(np.load(out / "clicks_tag.npy"), enc.video_tag[enc.clicks.videos])  # fmt: skip
    assert meta["bytes"] == sum(p.stat().st_size for p in out.rglob("*.npy"))
    for k, a in meta["arrays"].items():
        assert a["sha256"] == hashlib.sha256((out / k).read_bytes()).hexdigest(), k
