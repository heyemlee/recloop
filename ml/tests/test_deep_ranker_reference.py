"""The 27K reference (ml.deep_ranker.reference): at rate 1 it is stage 2's LightGBM, prediction for
prediction; its sample keeps the same rows however they are read."""

from __future__ import annotations

import json

import numpy as np

from ml.deep_ranker import baselines, prepare, reference
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import split as sp
from ml.tests.test_deep_ranker_pack import write_samples
from ml.tests.test_kuairand_prepare import _raw


def test_rate_one_is_stage_2s_lightgbm(tmp_path):
    raw, _ = _raw(tmp_path, users=150, videos=400, per_day=8)  # enough rows for real trees
    prepare.run("1K", raw, tmp_path / "out")
    prepared, split = tmp_path / "out" / "KuaiRand-1K", sp.Split()
    write_samples(prepared, split)
    r = reference.run("1K", 1.0, tmp_path / "out", tmp_path / "ref")
    assert r["sample"]["rows"] == r["sample"]["of"] == json.loads((prepared / "samples" / "samples.json").read_text())["rows"]["train"]  # fmt: skip

    frames, _, hist = baselines.parts(prepared, split)
    settings, preds = baselines.fit_predict(frames, hist.prior)
    for j, label in enumerate(kr.LABELS):
        assert r["settings"][label]["rounds"] == settings[label]["lgbm"]["rounds"], label
        for s in baselines.EVAL_SETS:
            got = np.load(tmp_path / "ref" / "1K" / f"{s}.npy")[:, j]
            np.testing.assert_array_equal(got, preds[s][label]["lgbm"], err_msg=f"{s} {label}")
    assert max(v["rounds"] for v in r["settings"].values()) > 1  # real trees for some label


def test_the_sample_keeps_a_share_of_rows_by_their_place():
    k = reference.kept(20220422, 1_000_000, 0.1)
    assert 0.099 < k.mean() < 0.101
    np.testing.assert_array_equal(reference.kept(20220422, 1000, 0.1), k[:1000])  # a prefix
    assert (reference.kept(20220423, 1000, 0.1) != k[:1000]).any()  # another day: other rows
    assert reference.kept(20220422, 10, 1.0).all()
