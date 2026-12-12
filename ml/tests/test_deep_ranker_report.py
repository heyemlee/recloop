"""ml.deep_ranker.report: which way a paired difference points, and the ablation table's marks."""

from ml.deep_ranker import report as rp
from ml.deep_ranker import train as tr


def _pair(diff: float, lo: float, hi: float) -> dict:
    return {"diff": diff, "ci95": [lo, hi]}


def _label(pair: dict) -> dict:
    """One label's models, every value 0.5, every paired difference `pair`."""
    ms = {m: {k: {"value": 0.5, "ci95": [0.4, 0.6]} for k in rp.METRICS} for m in rp.COLUMNS}
    for i, m in enumerate(rp.COLUMNS):
        if m in tr.STEPS:
            ms[m][f"minus_{rp.COLUMNS[i - 1]}"] = dict.fromkeys(rp.METRICS, pair)
    ms[tr.FINAL]["minus_lgbm"] = dict.fromkeys(rp.METRICS, pair)
    return {"models": ms}


def test_side_counts_a_lower_log_loss_as_better():
    up = _pair(0.01, 0.005, 0.02)
    assert rp._side(up, "auc") == 1
    assert rp._side(up, "logloss") == -1
    assert rp._side(_pair(-0.01, -0.02, 0.001), "auc") == 0


def test_ablation_marks_each_step_against_the_column_to_its_left():
    res = {t: _label(_pair(0.01, 0.005, 0.02)) for t in tr.TASKS}
    lines = rp._ablation({"results": {"test": res}}, {"results": {"test": res}}, "test")
    auc = next(x for x in lines if x.startswith("| Click AUC |"))
    logloss = next(x for x in lines if x.startswith("| Click Log loss |"))
    assert auc.count("▲") == logloss.count("▼") == len(tr.STEPS)
    assert rp._tally(res, tr.FINAL, "lgbm") == "better on 9 and worse on 3"
    level = {t: _label(_pair(0.0, -0.01, 0.01)) for t in tr.TASKS}
    assert rp._where(level, tr.FINAL, "lgbm").startswith("no different on any of the 12")
