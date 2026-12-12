"""The KuaiRand rankers' metrics (ml.deep_ranker.metrics) against scikit-learn and by hand."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import log_loss, roc_auc_score

from ml.deep_ranker import metrics as mt
from ml.eval import bootstrap as bs


def _data(n=2000, users=40, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.integers(0, users, n)
    p = np.round(rng.random(n), 2)  # ties
    y = (rng.random(n) < p).astype(np.float64)
    day = 20220506 + rng.integers(0, 3, n)
    return y, p, u, day


def test_auc_matches_sklearn_with_ties_and_weights():
    y, p, _, _ = _data()
    w = np.random.default_rng(1).integers(0, 4, len(y)).astype(np.float64)
    assert mt.auc(y, p) == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert mt.auc(y, p, w) == pytest.approx(roc_auc_score(y, p, sample_weight=w), abs=1e-12)
    assert mt.auc(y, np.zeros(len(y))) == pytest.approx(0.5)


def test_logloss_matches_sklearn_including_zero_and_one():
    y, p, _, _ = _data()
    p[:5], y[:5] = 0.0, 1.0  # clipped, as sklearn does
    p[5:10], y[5:10] = 1.0, 0.0
    w = np.random.default_rng(2).integers(1, 4, len(y)).astype(np.float64)
    assert mt.logloss(y, p) == pytest.approx(log_loss(y, p), rel=1e-12)
    assert mt.logloss(y, p, w) == pytest.approx(log_loss(y, p, sample_weight=w), rel=1e-12)


def _gauc(y, p, u, w=None):
    w = np.ones(len(y)) if w is None else w
    num = den = 0.0
    for user in np.unique(u):
        m = (u == user) & (w > 0)
        if 0 < y[m].sum() < m.sum():
            num += w[m].sum() * roc_auc_score(y[m], p[m])
            den += w[m].sum()
    return num / den


def _ndcg(y, p, u, day, tiebreak, w=None):
    w = np.ones(len(y)) if w is None else w
    num = den = 0.0
    for key in {(a, b) for a, b in zip(u, day, strict=True)}:
        m = np.flatnonzero((u == key[0]) & (day == key[1]))
        if y[m].sum() == 0 or w[m[0]] == 0:
            continue
        ranked = y[m[np.lexsort((tiebreak[m], -p[m]))]][: mt.K]
        dcg = (ranked / np.log2(np.arange(len(ranked)) + 2)).sum()
        ideal = (1 / np.log2(np.arange(min(int(y[m].sum()), mt.K)) + 2)).sum()
        num += w[m[0]] * dcg / ideal
        den += w[m[0]]
    return num / den


def _ece(y, p, w):
    bins = mt._deciles(p)
    return sum(abs((w * (y - p))[bins == b].sum()) for b in range(mt.BINS)) / w.sum()


def test_replicates_are_the_metrics_under_the_drawn_users_weights():
    y, p, u, day = _data()
    r = bs.Resampler.build(u)
    tiebreak = np.random.default_rng(3).permutation(len(y))
    values, reps = mt.scores(y, p, u, day, r, tiebreak)
    ones = np.ones(len(y))
    assert values["auc"] == pytest.approx(roc_auc_score(y, p), abs=1e-12)
    assert values["logloss"] == pytest.approx(log_loss(y, p), rel=1e-12)
    assert values["gauc"] == pytest.approx(_gauc(y, p, u), abs=1e-12)
    assert values["ndcg@10"] == pytest.approx(_ndcg(y, p, u, day, tiebreak), abs=1e-12)
    assert values["ece"] == pytest.approx(_ece(y, p, ones), abs=1e-12)
    for b in (0, 17, len(r.weights) - 1):
        w = r.weights[b, r.inverse]
        assert reps["auc"][b] == pytest.approx(roc_auc_score(y, p, sample_weight=w), abs=1e-12)
        assert reps["logloss"][b] == pytest.approx(log_loss(y, p, sample_weight=w), rel=1e-12)
        assert reps["gauc"][b] == pytest.approx(_gauc(y, p, u, w), abs=1e-12)
        assert reps["ndcg@10"][b] == pytest.approx(_ndcg(y, p, u, day, tiebreak, w), abs=1e-12)
        assert reps["ece"][b] == pytest.approx(_ece(y, p, w), abs=1e-12)


def test_ndcg_by_hand_and_ties_in_the_fixed_order():
    # one user, one day: positives at the 1st and 3rd place of p
    y = np.array([1.0, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    u, day = np.zeros(4, np.int64), np.full(4, 20220506)
    r = bs.Resampler.build(u, b=2)
    values, _ = mt.scores(y, p, u, day, r, np.arange(4))
    assert values["ndcg@10"] == pytest.approx((1 + 1 / 2) / (1 + 1 / np.log2(3)))
    # all tied: the tie order decides, whatever the rows' order
    flat = np.full(4, 0.5)
    first, _ = mt.scores(y, flat, u, day, r, np.array([0, 3, 1, 2]))  # rows 0, 2 first
    last, _ = mt.scores(y, flat, u, day, r, np.array([2, 0, 3, 1]))  # rows 1, 3 first
    assert first["ndcg@10"] == pytest.approx(1.0)
    assert last["ndcg@10"] == pytest.approx(
        (1 / np.log2(4) + 1 / np.log2(5)) / (1 + 1 / np.log2(3))
    )


def test_gauc_skips_users_with_one_label_and_ece_by_hand():
    y = np.array([1.0, 0, 1, 1, 0, 0])
    p = np.array([0.8, 0.2, 0.6, 0.9, 0.4, 0.3])
    u = np.array([0, 0, 1, 1, 2, 2])  # user 1 only positives, user 2 only negatives
    r = bs.Resampler.build(u, b=2)
    values, _ = mt.scores(y, p, u, np.full(6, 20220506), r, np.arange(6))
    assert values["gauc"] == pytest.approx(1.0)  # user 0 alone
    bins = mt._deciles(p)
    gaps = [(y - p)[bins == b].sum() for b in range(mt.BINS)]
    assert values["ece"] == pytest.approx(sum(abs(g) for g in gaps) / 6)


def test_evaluate_pairs_models_with_their_references():
    y, p, u, day = _data()
    worse = np.clip(p + np.random.default_rng(4).normal(0, 0.3, len(p)), 0, 1)
    preds = {"ref": p, "same": p.copy(), "worse": worse}
    pairs = [("same", "ref"), ("worse", "ref"), ("worse", "same")]
    out = mt.evaluate(y, u, day, preds, pairs=pairs)
    assert out["rows"] == len(y) and out["users"] == len(np.unique(u))
    assert "minus_ref" not in out["models"]["ref"]
    assert out["models"]["worse"]["minus_same"] == out["models"]["worse"]["minus_ref"]
    assert mt.values(y, u, day, worse) == {
        m: out["models"]["worse"][m]["value"] for m in mt.METRICS
    }
    same = out["models"]["same"]["minus_ref"]
    assert all(same[m]["diff"] == 0 and same[m]["ci95"] == [0.0, 0.0] for m in mt.METRICS)
    d = out["models"]["worse"]["minus_ref"]["auc"]
    assert d["diff"] < 0 and d["ci95"][0] <= d["diff"] <= d["ci95"][1] and d["ci95"][1] < 0
    lo, hi = out["models"]["ref"]["auc"]["ci95"]
    assert lo < out["models"]["ref"]["auc"]["value"] < hi
