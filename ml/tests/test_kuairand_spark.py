"""KuaiRand's Spark jobs against the code they stand in for, on the same synthetic data: the
processing (ml.deep_ranker.spark_job vs prepare: every Parquet file's schema, rows and their order,
and prepare.json) and the samples (spark_samples vs features.frame, tables, history's prior). They
run in the sample job's container (`make test-kuairand-spark`); without pyspark (the ml
environment) they are skipped."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

pytest.importorskip("pyspark")

from ml.deep_ranker import download as dl  # noqa: E402
from ml.deep_ranker import features as ft  # noqa: E402
from ml.deep_ranker import kuairand as kr  # noqa: E402
from ml.deep_ranker import prepare, spark_job, spark_samples  # noqa: E402
from ml.deep_ranker import split as sp  # noqa: E402
from ml.tests.test_kuairand_prepare import _raw, write_problems  # noqa: E402

# The CSVs in 4 KB splits, which Spark packs into tasks largest first: the job must still write
# each file's rows in their order.
SMALL_SPLITS = {"spark.sql.files.maxPartitionBytes": "4k"}
NOT_COMPARED = ("source", "manifest", "prepared_at", "seconds", "engine")


def _both(tmp_path, raw, version):
    d = kr.VERSIONS[version].directory
    prepare.run(version, raw, tmp_path / "prepare")
    spark_job.run(version, raw, tmp_path / "spark", partitions=4, tmp=tmp_path / "spark-tmp", conf=SMALL_SPLITS)  # fmt: skip
    return tmp_path / "prepare" / d, tmp_path / "spark" / d


def _assert_same(a, b) -> dict:
    files = sorted(str(p.relative_to(a)) for p in a.rglob("*.parquet"))
    assert files == sorted(str(p.relative_to(b)) for p in b.rglob("*.parquet"))
    for rel in files:
        ta, tb = pq.read_table(a / rel), pq.read_table(b / rel)
        assert ta.schema.equals(tb.schema), (rel, ta.schema, tb.schema)
        assert ta.equals(tb), rel
    ra, rb = (json.loads((d / "prepare.json").read_text()) for d in (a, b))
    assert rb["engine"]["spark"].startswith("4.")
    for k in NOT_COMPARED:
        ra.pop(k, None)
        rb.pop(k)
    assert ra == rb
    return rb


def test_spark_job_matches_prepare_on_problem_rows(tmp_path):
    raw, src = _raw(tmp_path)
    write_problems(src)
    report = _assert_same(*_both(tmp_path, raw, "1K"))
    standard = report["logs"]["standard"]
    assert standard["exact_copies_dropped"] == 1
    assert standard["duplicates"]["keys_with_differing_rows"] == 1
    assert "20220415" in standard["outputs"]
    assert report["log_types"]["duration_ms"] == "double"


def test_spark_job_matches_prepare_on_headerless_parts_and_the_manifest(tmp_path):
    raw, src = _raw(tmp_path, "27K", users=6, videos=30, per_day=1, headerless_parts=True)
    spec = kr.VERSIONS["27K"]
    check = dl.check(spec, src)
    headerless = spec.files["standard_log"][1]
    check["files"][headerless]["rows"] += 1
    (raw / "KuaiRand-27K.json").write_text(json.dumps({"check": check}))
    report = _assert_same(*_both(tmp_path, raw, "27K"))
    files = report["logs"]["standard"]["files"]
    assert len(files) == 4 and files[headerless]["same"] is False
    assert sum(f["same"] for f in files.values()) == 3


def _close(a: np.ndarray, b: np.ndarray, what: str) -> int:
    """Equal float32 values, NaN where NaN, or one step apart (log and log1p in Java and numpy
    may round the last bit differently); how many were one step apart."""
    assert a.dtype == b.dtype == np.float32, what
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    step = np.abs(a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64)) == 1
    assert (same | (step & np.isfinite(a))).all(), (what, a[~same][:5], b[~same][:5])
    return int((~same).sum())


def _frames_equal(want: pd.DataFrame, got: pd.DataFrame, what: str) -> int:
    assert list(got.columns) == list(want.columns), what
    assert len(got) == len(want), what
    steps = 0
    for c in want.columns:
        a, b = want[c].to_numpy(), got[c].to_numpy()
        assert a.dtype == b.dtype, (what, c, a.dtype, b.dtype)
        if a.dtype == np.float32:  # after a log or log1p
            steps += _close(a, b, f"{what}.{c}")
        else:  # NaN where NaN
            np.testing.assert_array_equal(a, b, err_msg=f"{what}.{c}")
    return steps


def test_spark_samples_match_the_feature_frames(tmp_path):
    raw, src = _raw(tmp_path)
    write_problems(src)
    prepare.run("1K", raw, tmp_path / "out")
    prepared = tmp_path / "out" / "KuaiRand-1K"
    report = spark_samples.run("1K", tmp_path / "out", partitions=4, tmp=tmp_path / "spark-tmp", conf=SMALL_SPLITS)  # fmt: skip
    split = sp.Split()
    tab, hist = ft.tables(prepared), ft.history(prepared, split)
    assert report["prior"] == dict(zip(kr.LABELS, hist.prior.tolist(), strict=True))
    samples = prepared / "samples"
    users = pq.read_table(samples / "users.parquet").to_pandas().set_index("user_id")
    videos = pq.read_table(samples / "videos.parquet").to_pandas().set_index("video_id")
    steps = _frames_equal(tab.users, users, "users") + _frames_equal(tab.videos, videos, "videos")
    np.testing.assert_array_equal(users.index, tab.users.index)
    np.testing.assert_array_equal(videos.index, tab.videos.index)
    r = split.ranges()
    for name, (log, part) in spark_samples.SETS.items():
        want = ft.frame(prepared, log, *r[part], tab, hist)
        files = sorted((samples / name).glob("*.parquet"))
        assert [f.stem for f in files] == [p.stem for p in sp.files(prepared, log, *r[part])]
        got = pd.concat([pq.read_table(f).to_pandas() for f in files], ignore_index=True)
        steps += _frames_equal(want, got, name)
        assert report["rows"][name] == len(want)
    assert list(spark_samples.COLUMNS) == list(want.columns)
    print(f"values one float32 step apart: {steps}")
