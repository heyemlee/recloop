"""The KuaiRand rankers' metrics (design §24.2), with user-level bootstrap intervals.

On one set of exposures, for one label (y in {0, 1}) and one model (p, the predicted probability):

  auc      ROC AUC, ties counted half (as sklearn's roc_auc_score)
  gauc     each user's AUC, averaged over the users with both labels, weighted by their rows
  logloss  mean binary cross-entropy, p clipped to [eps, 1 - eps] (as sklearn's log_loss)
  ece      10 bins of equal mass in p: the sum over the bins of |sum of (y - p)|, over the rows
  ndcg@10  per (user, day) with a positive: its exposures ranked by p, binary gains; the mean over
           those groups. Ties in p are broken in a fixed random order, the same for every model,
           so a model that ties many rows is not ranked by the order of the rows.

Intervals: users are resampled (ml.eval.bootstrap: B = 1000, seed 20261106); a user drawn k times
counts k times. The bins, the groups and the tie order are fixed on the whole set, so a
replicate only re-weights users. The models of a set share its replicates: a model's replicates
minus the reference's give the interval of the paired difference.
"""

from __future__ import annotations

import numpy as np

from ml.eval import bootstrap as bs

METRICS = ("auc", "gauc", "logloss", "ece", "ndcg@10")
LOWER_IS_BETTER = frozenset({"logloss", "ece"})
BINS = 10
K = 10
EPS = np.finfo(np.float64).eps
CHUNK = 20_000_000  # replicates x rows gathered at once by the AUC replicates


def _ranked(y: np.ndarray, p: np.ndarray):
    """The rows in order of p, the first row of each run of equal p, and y in that order."""
    order = np.argsort(p, kind="stable")
    ps = p[order]
    starts = np.flatnonzero(np.r_[True, ps[1:] != ps[:-1]])
    return order, starts, y[order]


def _auc_sorted(ys: np.ndarray, starts: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUC under each row of weights w (k, n), rows already in order of p: per run of equal p,
    its positives x (the negatives below it + half its own negatives)."""
    pos = np.add.reduceat(w * ys, starts, axis=1)
    neg = np.add.reduceat(w, starts, axis=1) - pos
    below = np.cumsum(neg, axis=1) - neg
    with np.errstate(invalid="ignore", divide="ignore"):
        return (pos * (below + 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1))


def auc(y, p, w=None) -> float:
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    w = np.ones(len(y)) if w is None else np.asarray(w, np.float64)
    order, starts, ys = _ranked(y, p)
    return float(_auc_sorted(ys, starts, w[order][None, :])[0])


def logloss(y, p, w=None) -> float:
    ll = _logloss_rows(np.asarray(y, np.float64), np.asarray(p, np.float64))
    return float(np.average(ll, weights=w))


def _logloss_rows(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def _user_auc(y: np.ndarray, p: np.ndarray, u: np.ndarray, n_users: int):
    """Each user's AUC (nan without both labels) and rows: Mann-Whitney with tied ranks averaged."""
    order = np.lexsort((p, u))
    us, ps, ys = u[order], p[order], y[order]
    n = len(y)
    first_of_run = np.r_[True, (us[1:] != us[:-1]) | (ps[1:] != ps[:-1])]
    run_start = np.flatnonzero(first_of_run)
    run_end = np.r_[run_start[1:], n]
    first_of_user = np.r_[True, us[1:] != us[:-1]]
    user_start = np.flatnonzero(first_of_user)
    run = np.cumsum(first_of_run) - 1
    block = np.cumsum(first_of_user) - 1
    rank = (run_start[run] + run_end[run] + 1) / 2 - user_start[block]  # 1-based, within user
    rows = np.bincount(us, minlength=n_users).astype(np.float64)
    pos = np.bincount(us, weights=ys, minlength=n_users)
    neg = rows - pos
    rank_sum = np.bincount(us, weights=rank * ys, minlength=n_users)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (rank_sum - pos * (pos + 1) / 2) / (pos * neg), rows


def _ndcg_groups(y, p, u, day, tiebreak):
    """NDCG@K of every (user, day) group with a positive, and the group's user."""
    order = np.lexsort((tiebreak, -p, day, u))
    us, ds, ys = u[order], day[order], y[order]
    first = np.r_[True, (us[1:] != us[:-1]) | (ds[1:] != ds[:-1])]
    group = np.cumsum(first) - 1
    start = np.flatnonzero(first)
    rank = np.arange(len(y)) - start[group]
    top = rank < K
    gain = np.where(top, ys / np.log2(rank + 2.0), 0.0)
    dcg = np.bincount(group, weights=gain)
    positives = np.bincount(group, weights=ys)
    ideal = np.r_[0.0, np.cumsum(1 / np.log2(np.arange(K) + 2.0))]
    has = positives > 0
    return dcg[has] / ideal[np.minimum(positives[has], K).astype(int)], us[start][has]


def _deciles(p: np.ndarray) -> np.ndarray:
    edges = np.quantile(p, np.linspace(0, 1, BINS + 1)[1:-1])
    return np.searchsorted(edges, p, side="right")


def _ratio(w: np.ndarray, num: np.ndarray, den: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ num) / (w @ den)


def scores(y, p, users, days, r: bs.Resampler, tiebreak) -> tuple[dict, dict]:
    """Every metric's value and its B replicates, for one model on one set; r = the set's
    resampler (built on `users`), tiebreak = the set's tie order."""
    y, p = np.asarray(y, np.float64), np.asarray(p, np.float64)
    u, w = r.inverse, r.weights
    n_users = w.shape[1]
    values, reps = {}, {}

    order, starts, ys = _ranked(y, p)
    values["auc"] = float(_auc_sorted(ys, starts, np.ones((1, len(y))))[0])
    u_sorted, k = u[order], max(1, CHUNK // len(y))
    reps["auc"] = np.concatenate(
        [_auc_sorted(ys, starts, w[i : i + k][:, u_sorted]) for i in range(0, len(w), k)]
    )

    user_auc, rows = _user_auc(y, p, u, n_users)
    ok = ~np.isnan(user_auc)
    num, den = np.where(ok, rows * user_auc, 0.0), np.where(ok, rows, 0.0)
    values["gauc"] = float(num.sum() / den.sum())
    reps["gauc"] = _ratio(w, num, den)

    ll = _logloss_rows(y, p)
    values["logloss"] = float(ll.mean())
    reps["logloss"] = r.replicates(ll)

    gap = np.bincount(u * BINS + _deciles(p), weights=y - p, minlength=n_users * BINS)
    gap = gap.reshape(n_users, BINS)
    values["ece"] = float(np.abs(gap.sum(0)).sum() / len(y))
    with np.errstate(invalid="ignore", divide="ignore"):
        reps["ece"] = np.abs(w @ gap).sum(1) / (w @ rows)

    ndcg, group_user = _ndcg_groups(y, p, u, np.asarray(days), tiebreak)
    s = np.bincount(group_user, weights=ndcg, minlength=n_users)
    c = np.bincount(group_user, minlength=n_users).astype(np.float64)
    values["ndcg@10"] = float(s.sum() / c.sum())
    reps["ndcg@10"] = _ratio(w, s, c)
    return values, reps


def _ci(reps: np.ndarray) -> list[float]:
    lo, hi = np.nanquantile(reps, [bs.ALPHA / 2, 1 - bs.ALPHA / 2])
    return [float(lo), float(hi)]


def values(y, users, days, p) -> dict[str, float]:
    """Every metric's value as `evaluate` gives it, without the intervals."""
    users = np.asarray(users)
    tiebreak = np.random.default_rng(bs.SEED).permutation(len(users))
    return scores(y, p, users, days, bs.Resampler.build(users, b=1), tiebreak)[0]


def evaluate(y, users, days, preds: dict[str, np.ndarray], pairs=()) -> dict:
    """Every metric of every model on one set for one label: the value with its 95% interval,
    the mean prediction, and for each (model, reference) in `pairs` the model minus the
    reference (paired), under the model's `minus_<reference>`."""
    users = np.asarray(users)
    r = bs.Resampler.build(users)
    tiebreak = np.random.default_rng(bs.SEED).permutation(len(users))
    models, reps = {}, {}
    for name, p in preds.items():
        values, reps[name] = scores(y, p, users, days, r, tiebreak)
        models[name] = {m: {"value": values[m], "ci95": _ci(reps[name][m])} for m in METRICS}
        models[name]["mean_p"] = float(np.mean(p))
    for name, ref in pairs:
        models[name][f"minus_{ref}"] = {
            m: {
                "diff": models[name][m]["value"] - models[ref][m]["value"],
                "ci95": _ci(reps[name][m] - reps[ref][m]),
            }
            for m in METRICS
        }
    y = np.asarray(y)
    return {
        "rows": int(len(y)),
        "users": int(r.weights.shape[1]),
        "positives": int(y.sum()),
        "models": models,
    }
