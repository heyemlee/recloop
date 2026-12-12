"""The deep ranker's network (ml.deep_ranker.model) and stage 3's run (ml.deep_ranker.train), on
hand-made batches and on the synthetic dataset, on the CPU."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.special import expit

from ml.deep_ranker import baselines, prepare, spark_samples, synthetic, train
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import metrics as mt
from ml.deep_ranker import model as md


def _batch(sizes: md.Sizes, n: int = 6, length: int = 5) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    seq = torch.randint(1, sizes.videos, (n, length), generator=g)
    seq[0], seq[1, :3] = 0, 0  # no clicks; two clicks
    return {
        "cats": torch.randint(0, 3, (n, len(sizes.fields)), generator=g),  # 0 = missing
        "num": torch.randn(n, sizes.numeric, generator=g),
        "user": torch.randint(0, sizes.users, (n,), generator=g),
        "video": torch.randint(1, sizes.videos, (n,), generator=g),
        "tag": torch.randint(0, sizes.tags, (n,), generator=g),
        "seq_video": seq,
        "seq_tag": torch.randint(0, sizes.tags, (n, length), generator=g),
    }


def test_network_reads_padding_and_missing_codes_as_nothing():
    sizes = md.Sizes(fields=(3, 3), users=4, videos=9, tags=5, numeric=2)
    for cfg in train.ABLATION.values():
        torch.manual_seed(0)
        m = md.Ranker(cfg, sizes).eval()
        b = _batch(sizes)
        with torch.no_grad():
            out = m(b)
            assert out.shape == (6, len(kr.LABELS))
            other = {k: v.clone() for k, v in b.items()}
            pad = b["seq_video"] == 0
            other["seq_tag"][pad] = (other["seq_tag"][pad] + 1) % sizes.tags
            m.fields.weight[m.offsets] += 1.0  # the missing codes' rows
            assert torch.allclose(m(other), out)
            if cfg.attention:
                att = m.attend(b["video"], b["tag"], b["seq_video"], b["seq_tag"])
                assert torch.equal(att[0], torch.zeros(md.ITEM_DIM))


def test_platt_recovers_a_known_miscalibration():
    rng = np.random.default_rng(0)
    z = rng.normal(size=50_000)
    y = (rng.random(len(z)) < expit(2 * z - 1)).astype(np.float64)
    p = expit(z).astype(np.float32)
    c = train.platt(y, p)
    assert c["a"] == pytest.approx(2, abs=0.05) and c["b"] == pytest.approx(-1, abs=0.05)
    assert mt.logloss(y, train.calibrate(p, c)) < mt.logloss(y, p)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kuairand")
    synthetic.write(tmp / "raw", "1K", users=30, videos=200, per_day=20)
    prepare.run("1K", tmp / "raw", tmp / "prepared")
    baselines.run("1K", prepared_root=tmp / "prepared", out_root=tmp / "base", report_path=tmp / "b.md")  # fmt: skip
    return tmp


def _run(prepared, base) -> dict:
    out = prepared / "deep"
    train.run("1K", prepared_root=prepared / "prepared", baselines_root=base, out_root=out, report_path=prepared / "deep.md", device="cpu")  # fmt: skip
    return json.loads((out / "1K" / "eval.json").read_text())


def _timeless(e: dict) -> dict:
    e = json.loads(json.dumps(e))
    e.pop("seconds")
    for runs in e["runs"].values():
        for r in runs:
            r.pop("seconds")
            for check in r["checks"]:
                check.pop("seconds")
    return e


def test_run_end_to_end_on_the_cpu_and_reruns_give_the_same_numbers(prepared, monkeypatch):
    monkeypatch.setattr(train, "SEEDS", (1, 2))
    monkeypatch.setattr(train, "MAX_EPOCHS", 2)
    monkeypatch.setattr(train, "BATCH", 512)
    e = _run(prepared, prepared / "base")
    stage2 = json.loads((prepared / "base" / "1K" / "eval.json").read_text())
    assert set(e["runs"]) == set(train.CONFIGS)
    assert all(len(r) == 2 and 0 < r[0]["best_epoch"] <= 2 for r in e["runs"].values())
    for s in train.EVAL_SETS:
        for t in kr.LABELS:
            ms = e["results"][s][t]["models"]
            assert ms["lgbm"]["auc"]["value"] == pytest.approx(stage2["results"][s][t]["models"]["lgbm"]["auc"]["value"], abs=1e-6)  # fmt: skip
            assert {"minus_mlp", "minus_lgbm"} <= set(ms["dcn"])
            assert "minus_single" in ms["mmoe"] and "minus_single" in ms["up_is_like"]
            assert ms["platt_valid"]["auc"]["value"] == pytest.approx(ms["mmoe"]["auc"]["value"])
            assert ("platt_random_valid" in ms) == (s == "random_test")
            assert e["seeds"][s][t]["mmoe"]["auc"][0] == ms["mmoe"]["auc"]["value"]
            assert len(e["seeds"][s][t]["single"]["gauc"]) == 2
    preds = pd.read_parquet(prepared / "deep" / "1K" / "predictions.parquet")
    assert len(preds) == e["rows"]["test"] + e["rows"]["random_test"]
    text = (prepared / "deep.md").read_bytes()
    assert text.decode().count("| LightGBM |") == len(train.EVAL_SETS) * len(kr.LABELS)
    train.write_report(prepared / "deep", prepared / "deep.md")
    assert (prepared / "deep.md").read_bytes() == text
    assert _timeless(_run(prepared, prepared / "base")) == _timeless(e)


def test_run_refuses_predictions_of_other_rows(prepared, monkeypatch):
    stored = pd.read_parquet(prepared / "base" / "1K" / "predictions.parquet")
    stored.loc[0, "is_click"] = 1 - stored.loc[0, "is_click"]
    (prepared / "other" / "1K").mkdir(parents=True)
    stored.to_parquet(prepared / "other" / "1K" / "predictions.parquet", index=False)
    monkeypatch.setattr(train, "fit", None)  # never reached
    with pytest.raises(SystemExit, match="not these rows"):
        _run(prepared, prepared / "other")


def test_the_spark_samples_cover_the_trainers_sets():
    assert spark_samples.SETS == train.SETS  # spark_samples cannot import train (torch)
