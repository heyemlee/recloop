"""Exposure features (ml.deep_ranker.features) and the stage 2 baselines
(ml.deep_ranker.baselines), on hand-made counts and on the synthetic dataset."""

from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq
import pytest

from ml.deep_ranker import baselines, prepare, synthetic
from ml.deep_ranker import features as ft
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import split as sp


def test_counts_are_the_days_before():
    key = np.array([5, 5, 5, 7, 5])
    day = np.array([10, 10, 12, 10, 15])
    labels = np.array([[1], [0], [1], [1], [1]], dtype=np.float64)
    c = ft.Counts(key, day, labels)
    got = c.before(np.array([5, 5, 5, 5, 7, 7, 9]), np.array([10, 11, 12, 16, 10, 11, 20]))
    assert got.tolist() == [[0, 0], [2, 1], [2, 1], [4, 3], [0, 0], [1, 1], [0, 0]]


def test_clicks_are_the_last_ones_of_the_days_before():
    user, video = np.array([1, 1, 1, 1, 2]), np.array([10, 11, 12, 13, 20])
    day, time_ms = np.array([5, 5, 6, 7, 5]), np.array([2, 1, 3, 4, 1])  # user 1: 11, 10, 12, 13
    c = ft.Clicks(user, video, day, time_ms)
    got = c.before(np.array([1, 1, 1, 2, 3]), np.array([5, 7, 8, 6, 9]), length=2)
    assert got.tolist() == [[-1, -1], [10, 12], [12, 13], [-1, 20], [-1, -1]]


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kuairand")
    synthetic.write(tmp / "raw", "1K", users=30, videos=200, per_day=20)
    prepare.run("1K", tmp / "raw", tmp / "prepared")
    return tmp


def test_frame_counts_only_earlier_standard_days(prepared):
    root = prepared / "prepared" / "KuaiRand-1K"
    split = sp.Split()
    df = ft.frame(root, "standard", 20220425, 20220425, ft.tables(root), ft.history(root, split))
    log = sp.read(root, "standard", split.first, 20220424).to_pandas()  # the days before
    expected = log.groupby("user_id").agg(n=("date", "size"), clicks=("is_click", "sum"))
    got = df.groupby("user_id")[["user_n", "user_is_click"]].first()
    assert (got["user_n"] == expected["n"].reindex(got.index, fill_value=0)).all()
    assert (got["user_is_click"] == expected["clicks"].reindex(got.index, fill_value=0)).all()
    assert df[list(ft.CATEGORICAL)].dtypes.eq(np.int32).all()
    assert df[list(ft.NUMERIC)].dtypes.eq(np.float32).all()


def test_baselines_run_end_to_end_and_reruns_give_the_same_report(prepared):
    out, report = prepared / "out", prepared / "deep_ranker.md"

    def run():
        baselines.run("1K", prepared_root=prepared / "prepared", out_root=out, report_path=report)
        e = json.loads((out / "1K" / "eval.json").read_text())
        e.pop("seconds")
        return e, report.read_bytes()

    first, text = run()
    for s in baselines.EVAL_SETS:
        for label in kr.LABELS:
            models = first["results"][s][label]["models"]
            assert list(models) == list(baselines.MODELS)
            assert "minus_lgbm" in models["hist"] and "minus_lgbm" in models["lr"]
            assert 0 < models["lgbm"]["auc"]["value"] < 1
    preds = pq.read_table(out / "1K" / "predictions.parquet").to_pandas()
    assert len(preds) == first["rows"]["test"] + first["rows"]["random_test"]
    assert text.decode().count("| LightGBM |") == len(baselines.EVAL_SETS) * len(kr.LABELS)
    assert run() == (first, text)
