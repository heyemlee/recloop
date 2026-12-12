"""The store's deep ranker (ml/models/deep.py, train_deep.py): inputs, training, ONNX."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ml.eval.splits import HISTORY_LEN, NUM_ITEMS
from ml.models import deep, train_deep
from ml.ranking import features as feat

F = len(feat.FEATURES)
RANK = feat.FEATURES.index("sasrec_rank")
SCORE = feat.FEATURES.index("sasrec_score")


def synthetic(queries=40, cands=12, items=50, seed=0):
    """Queries whose target has the best sasrec_score, so a ranker can learn it."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(queries, cands, F)).astype(np.float32)
    for f in deep.LOG_COLUMNS:  # ranks are >= 1
        x[..., feat.FEATURES.index(f)] = rng.integers(1, 200, size=(queries, cands))
    x[rng.random(x.shape) < 0.2] = np.nan  # missing values
    ids = np.stack([rng.permutation(items)[:cands] for _ in range(queries)]).astype(np.int64)
    ids[:5, -3:] = -1  # padded slots
    x[ids < 0] = np.nan
    slot = rng.integers(0, cands - 3, size=queries).astype(np.int64)
    x[np.arange(queries), slot, SCORE] = 4.0
    hist = rng.integers(0, items, size=(queries, HISTORY_LEN)).astype(np.int64)
    hist[:10, :4] = -1  # short histories
    hist[0] = -1  # none at all
    vectors = rng.normal(size=(items, 8)).astype(np.float32)
    return vectors, (x, ids, hist, slot)


def test_standardisation_reads_ranks_as_logs_and_skips_missing():
    rows = np.full((4, F), np.nan, dtype=np.float32)
    rows[:, RANK] = [1, np.e, np.e**2, np.nan]
    rows[:, SCORE] = [1, 2, 3, 4]
    mean, std = deep.standardisation(rows)
    assert mean[RANK] == pytest.approx(1.0) and std[RANK] == pytest.approx(np.sqrt(2 / 3))
    assert mean[SCORE] == pytest.approx(2.5)
    never = [i for i, f in enumerate(feat.FEATURES) if f not in ("sasrec_rank", "sasrec_score")]
    assert (mean[never] == 0).all() and (std[never] == 1).all()  # always missing: unchanged


def test_scores_do_not_depend_on_the_other_candidates_or_the_padding():
    vectors, (x, ids, hist, _) = synthetic()
    net = deep.Net(vectors, *deep.standardisation(x[ids >= 0]))
    s = deep.predict(net, x, ids, hist)
    assert np.isfinite(s).all()
    bad = x.copy()
    bad[..., RANK] = 0  # a rank that cannot happen still gives a finite score
    assert np.isfinite(deep.predict(net, bad, ids, hist)).all()
    perm = np.random.default_rng(1).permutation(ids.shape[1])
    s2 = deep.predict(net, x[:, perm], ids[:, perm], hist)
    np.testing.assert_allclose(s2, s[:, perm], rtol=0, atol=1e-5)
    one = deep.predict(net, x[:, :1], ids[:, :1], hist)  # a request of one candidate
    np.testing.assert_allclose(one[:, 0], s[:, 0], rtol=0, atol=1e-5)
    short = np.full_like(hist[3:4], -1)  # the same history with more padding
    short[0, -5:] = hist[3, -5:]
    longer = np.concatenate([np.full((1, 3), -1), short], axis=1)
    np.testing.assert_allclose(
        deep.predict(net, x[3:4], ids[3:4], longer),
        deep.predict(net, x[3:4], ids[3:4], short),
        rtol=0,
        atol=1e-5,
    )


def test_training_learns_and_repeats_exactly():
    vectors, data = synthetic()
    params = deep.DeepParams(max_epochs=6, batch=8)
    idx = np.arange(len(data[0]))
    a = train_deep.fit(params, vectors, data, idx, epochs=6)
    b = train_deep.fit(params, vectors, data, idx, epochs=6)  # same process, same threads
    assert a.curve[-1]["train_loss"] < a.curve[0]["train_loss"]
    for k, v in a.net.state_dict().items():
        assert torch.equal(v, b.net.state_dict()[k]), k
    frozen = train_deep.fit(deep.DeepParams(freeze=True, batch=8), vectors, data, idx, epochs=2)
    assert torch.equal(frozen.net.item.weight[1:], torch.from_numpy(vectors))
    assert (frozen.net.item.weight[0] == 0).all()


def test_early_stopping_keeps_the_best_epoch():
    vectors, data = synthetic()
    x, ids, hist, slot = data
    target = np.where(slot >= 0, ids[np.arange(len(ids)), np.maximum(slot, 0)], -1)
    held = (np.arange(30, 40), target[30:40], np.arange(NUM_ITEMS))
    params = deep.DeepParams(max_epochs=8, patience=2, batch=8)
    run = train_deep.fit(params, vectors, data, np.arange(30), held)
    best = max(run.curve, key=lambda p: p["NDCG@10"])
    assert run.best_epoch == min(p["epoch"] for p in run.curve if p["NDCG@10"] == best["NDCG@10"])
    assert len(run.curve) <= 8


def test_target_slots():
    items = np.array([[3, 1, 2], [4, 5, -1], [-1, -1, -1]])
    assert train_deep.target_slots(items, np.array([2, 7, -1])).tolist() == [2, -1, -1]


def test_onnx_serves_what_pytorch_scores(tmp_path):
    ort = pytest.importorskip("onnxruntime")
    vectors, (x, ids, hist, _) = synthetic()
    net = deep.Net(vectors, *deep.standardisation(x[ids >= 0]))
    path = tmp_path / "deep.onnx"
    deep.export_onnx(net, path)
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for q in (0, 3, 7):  # no history, a short one, a full one
        for n in (1, 5, ids.shape[1]):
            keep = ids[q, :n] >= 0
            feats, items = x[q, :n][keep], ids[q, :n][keep]
            got = sess.run(None, {"features": feats, "items": items, "history": hist[q]})[0]
            want = deep.predict(net, feats[None], items[None], hist[q : q + 1])[0]
            assert got.shape == (len(items), len(deep.TARGETS))
            np.testing.assert_allclose(got[:, 0], want, rtol=0, atol=1e-4)


def test_save_and_load_give_the_same_scores(tmp_path):
    vectors, (x, ids, hist, _) = synthetic()
    net = deep.Net(vectors, *deep.standardisation(x[ids >= 0]))
    tuning = {"features": list(feat.FEATURES)}
    deep.Deep(None, None, net, deep.DeepParams(), 3).save(tmp_path, tuning)
    loaded, t = deep.Deep.load(tmp_path, None, None)
    assert t == tuning and loaded.epochs == 3
    np.testing.assert_array_equal(
        deep.predict(loaded.net, x, ids, hist), deep.predict(net, x, ids, hist)
    )
