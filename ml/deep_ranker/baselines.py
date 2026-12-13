"""Stage 2 of the deep multi-task ranker (design §24.5): three baselines, one model per label, on a
prepared KuaiRand version -> artifacts/deep_ranker/baselines/<version>/ (eval.json, and the test
sets' predictions in predictions.parquet) and docs/results/deep_ranker.md.

Rows (ml.deep_ranker.split): train = the standard exposures of 04-22..05-03, valid = 05-04..05-05,
test = 05-06..05-08, random_test = the random exposures of the test days. Features:
ml.deep_ranker.features. Each model is fit on train, its settings are chosen on valid by log
loss, and it is scored once on test and random_test (ml.deep_ranker.metrics; paired differences
against LightGBM).

  hist  the historical rate: (video positives + a x user rate) / (video exposures + a), with
        user rate = (user positives + b x prior) / (user exposures + b), the counts of the days
        before the exposure's (features.COUNTS); a and b from GRID
  lr    sklearn LogisticRegression (lbfgs): NUMERIC standardized on train, a missing flag for
        each numeric column with NaN in train (the NaN set to the mean), the categories with at
        most LR_MAX_CATEGORIES codes in train one-hot (unseen codes: no column); C from LR_C
  lgbm  LightGBM, binary objective, LGB_PARAMS (one thread, deterministic): NUMERIC, and
        CATEGORICAL as categories; rounds by early stopping on valid's log loss

The same data gives the same eval.json (except `seconds`) and the same report.

Usage: python -m ml.deep_ranker.baselines [--version 1K] [--report]   (--report only re-renders
docs/results/deep_ranker.md from the eval.json files)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from ml import paths
from ml.deep_ranker import features as ft
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import metrics as mt
from ml.deep_ranker import split as sp

OUT = paths.ARTIFACTS / "deep_ranker" / "baselines"
REPORT = paths.RESULTS / "deep_ranker.md"
SEED = 20261106
GRID = (1.0, 3.0, 10.0, 30.0, 100.0)
LR_C = (0.1, 1.0, 10.0)
LR_MAX_CATEGORIES = 64
LGB_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "lambda_l2": 1.0,
    "seed": SEED,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 1,
    "verbose": -1,
}
MAX_ROUNDS, EARLY_STOPPING = 1000, 30
MODELS = {"hist": "Historical rate", "lr": "Logistic regression", "lgbm": "LightGBM"}
REFERENCE = "lgbm"
EVAL_SETS = {"test": "Test", "random_test": "Random test"}


SETS = {"train": ("standard", "train"), "valid": ("standard", "valid"), "test": ("standard", "test"), "random_test": ("random", "test")}  # fmt: skip


def parts(prepared: Path, split: sp.Split, sets: dict = SETS) -> tuple[dict[str, pd.DataFrame], ft.Tables, ft.History]:  # fmt: skip
    """The sets' feature frames (set: (log, part of the split)), the tables and the history."""
    tab, hist = ft.tables(prepared), ft.history(prepared, split)
    r = split.ranges()
    out = {name: ft.frame(prepared, log, *r[part], tab, hist) for name, (log, part) in sets.items()}
    return out, tab, hist


def hist_predict(df: pd.DataFrame, label: str, prior: float, a: float, b: float) -> np.ndarray:
    def col(c):
        return df[c].to_numpy(np.float64)

    user = (col(f"user_{label}") + b * prior) / (col("user_n") + b)
    return (col(f"video_{label}") + a * user) / (col("video_n") + a)


class LRDesign:
    """Train's standardization, missing flags and one-hot columns, applied to any part."""

    def __init__(self, train: pd.DataFrame):
        x = train[list(ft.NUMERIC)].to_numpy(np.float64)
        self.mean = np.nanmean(x, axis=0)
        scale = np.nanstd(x, axis=0)
        self.scale = np.where(scale > 0, scale, 1.0)
        self.flags = np.flatnonzero(np.isnan(x).any(axis=0))
        self.onehot = {}
        for c in ft.CATEGORICAL:
            codes = np.unique(train[c].to_numpy())
            codes = codes[codes >= 0]
            if 1 < len(codes) <= LR_MAX_CATEGORIES:
                self.onehot[c] = codes

    def describe(self) -> dict:
        return {
            "numeric": len(ft.NUMERIC),
            "missing_flags": [ft.NUMERIC[i] for i in self.flags],
            "one_hot": {c: len(v) for c, v in self.onehot.items()},
            "left_out": [c for c in ft.CATEGORICAL if c not in self.onehot],
        }

    def numeric(self, df: pd.DataFrame) -> np.ndarray:
        """NUMERIC standardized (NaN -> 0, the mean), then the missing flags."""
        x = (df[list(ft.NUMERIC)].to_numpy(np.float64) - self.mean) / self.scale
        missing = np.isnan(x)
        flags = missing[:, self.flags].astype(np.float64)
        x[missing] = 0.0
        return np.hstack([x, flags])

    def matrix(self, df: pd.DataFrame) -> sparse.csr_matrix:
        rows, cols, width = [], [], 0
        for c, codes in self.onehot.items():
            v = df[c].to_numpy()
            pos = np.searchsorted(codes, v)
            hit = codes[np.minimum(pos, len(codes) - 1)] == v
            rows.append(np.flatnonzero(hit).astype(np.int32))
            cols.append((width + pos[hit]).astype(np.int32))
            width += len(codes)
        r, c = np.concatenate(rows), np.concatenate(cols)
        onehot = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(df), width))
        return sparse.hstack([sparse.csr_matrix(self.numeric(df)), onehot], format="csr")


def lgb_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[list(ft.CATEGORICAL + ft.NUMERIC)].to_numpy(np.float32)


def fit_predict(data: dict[str, pd.DataFrame], prior: np.ndarray) -> tuple[dict, dict]:
    """Settings and predictions on the evaluation sets: {label: {model: ...}}."""
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression

    settings = {label: {} for label in kr.LABELS}
    preds = {s: {label: {} for label in kr.LABELS} for s in EVAL_SETS}
    valid = data["valid"]

    for j, label in enumerate(kr.LABELS):
        trials = [(mt.logloss(valid[label], hist_predict(valid, label, prior[j], a, b)), a, b) for a in GRID for b in GRID]  # fmt: skip
        ll, a, b = min(trials)
        settings[label]["hist"] = {"a": a, "b": b, "valid_logloss": ll}
        for s in EVAL_SETS:
            preds[s][label]["hist"] = hist_predict(data[s], label, prior[j], a, b)
        print(f"hist      {label}: a {a:g}, b {b:g}, valid log loss {ll:.5f}", flush=True)

    design = LRDesign(data["train"])
    x = {name: design.matrix(df) for name, df in data.items()}
    for label in kr.LABELS:
        best = None
        for c in LR_C:
            model = LogisticRegression(C=c, max_iter=1000, solver="lbfgs")
            model.fit(x["train"], data["train"][label].to_numpy())
            ll = mt.logloss(valid[label], model.predict_proba(x["valid"])[:, 1])
            print(f"lr        {label}: C {c:g}, valid log loss {ll:.5f}, {model.n_iter_[0]} iterations", flush=True)  # fmt: skip
            if best is None or ll < best[0]:
                best = (ll, c, model)
        ll, c, model = best
        settings[label]["lr"] = {"C": c, "valid_logloss": ll, "iterations": int(model.n_iter_[0])}
        for s in EVAL_SETS:
            preds[s][label]["lr"] = model.predict_proba(x[s])[:, 1]
    del x

    names = list(ft.CATEGORICAL + ft.NUMERIC)
    m = {name: lgb_matrix(df) for name, df in data.items()}
    for label in kr.LABELS:
        train = lgb.Dataset(m["train"], data["train"][label].to_numpy(), feature_name=names, categorical_feature=list(ft.CATEGORICAL))  # fmt: skip
        val = lgb.Dataset(m["valid"], valid[label].to_numpy(), reference=train)
        booster = lgb.train(
            LGB_PARAMS | {"metric": "binary_logloss"},
            train,
            num_boost_round=MAX_ROUNDS,
            valid_sets=[val],
            callbacks=[lgb.early_stopping(EARLY_STOPPING, verbose=False)],
        )
        rounds = booster.best_iteration
        ll = booster.best_score["valid_0"]["binary_logloss"]
        settings[label]["lgbm"] = {"rounds": rounds, "valid_logloss": float(ll)}
        for s in EVAL_SETS:
            preds[s][label]["lgbm"] = booster.predict(m[s], num_iteration=rounds)
        print(f"lgbm      {label}: {rounds} rounds, valid log loss {ll:.5f}", flush=True)
    settings["lr_design"] = design.describe()
    return settings, preds


def run(
    version: str,
    split: sp.Split | None = None,
    prepared_root: Path = paths.KUAIRAND_PREPARED,
    out_root: Path = OUT,
    report_path: Path = REPORT,
) -> dict:
    t0 = time.monotonic()
    split = split or sp.Split()
    prepared = prepared_root / kr.VERSIONS[version].directory
    if not (prepared / "prepare.json").exists():
        raise SystemExit(f"{prepared} is not prepared: run `make kuairand-prepare KUAIRAND={version}`")  # fmt: skip
    data, _, hist = parts(prepared, split)
    prior = hist.prior
    print("rows      " + ", ".join(f"{k} {len(v):,}" for k, v in data.items()), flush=True)
    settings, preds = fit_predict(data, prior)

    results = {}
    for s in EVAL_SETS:
        df = data[s]
        results[s] = {
            label: mt.evaluate(
                df[label].to_numpy(),
                df["user_id"].to_numpy(),
                df["date"].to_numpy(),
                preds[s][label],
                pairs=[(m, REFERENCE) for m in MODELS if m != REFERENCE],
            )
            for label in kr.LABELS
        }
        print(f"evaluated {s}", flush=True)

    out = out_root / version
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for s in EVAL_SETS:
        df = data[s][["user_id", "video_id", "date", *kr.LABELS]].copy()
        df.insert(0, "set", s)
        for label in kr.LABELS:
            for model in MODELS:
                df[f"{model}_{label}"] = preds[s][label][model].astype(np.float32)
        frames.append(df)
    pd.concat(frames, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)

    report = {
        "version": version,
        "split": split.ranges(),
        "rows": {k: len(v) for k, v in data.items()},
        "rates": {
            k: {label: float(v[label].mean()) for label in kr.LABELS} for k, v in data.items()
        },
        "history_prior": dict(zip(kr.LABELS, map(float, prior), strict=True)),
        "settings": settings,
        "lgb_params": LGB_PARAMS,
        "results": results,
        "overlap": json.loads((prepared / "prepare.json").read_text()).get("overlap"),
        "seconds": round(time.monotonic() - t0, 1),
    }
    (out / "eval.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote     {out / 'eval.json'}")
    write_report(out_root, report_path)
    return report


# --- the report ----------------------------------------------------------------------------

METRIC_NAMES = {"auc": "AUC", "gauc": "GAUC", "logloss": "Log loss", "ece": "ECE", "ndcg@10": "NDCG@10"}  # fmt: skip
LABEL_NAMES = {"is_click": "Click (`is_click`)", "long_view": "Long view (`long_view`)", "is_like": "Like (`is_like`)"}  # fmt: skip


NO_INTERVAL = frozenset({"ece"})  # resampling inflates a sum of absolute values


def _value(v: dict, metric: str) -> str:
    if metric in NO_INTERVAL:
        return f"{v['value']:.4f}"
    lo, hi = v["ci95"]
    return f"{v['value']:.4f} [{lo:.4f}, {hi:.4f}]"


def _diff(v: dict, metric: str) -> str:
    if metric in NO_INTERVAL:
        return f"{v['diff']:+.4f}"
    lo, hi = v["ci95"]
    return f"{v['diff']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def _table(res: dict) -> list[str]:
    lines = [
        "| Model | " + " | ".join(METRIC_NAMES.values()) + " |",
        "|---|" + "---|" * len(METRIC_NAMES),
    ]
    for model, name in MODELS.items():
        m = res["models"][model]
        lines.append(f"| {name} | " + " | ".join(_value(m[k], k) for k in METRIC_NAMES) + " |")
    for model, name in MODELS.items():
        if model != REFERENCE:
            d = res["models"][model][f"minus_{REFERENCE}"]
            lines.append(f"| {name} − {MODELS[REFERENCE]} | " + " | ".join(_diff(d[k], k) for k in METRIC_NAMES) + " |")  # fmt: skip
    return lines


def _day(d: int) -> str:
    return f"{d // 100 % 100:02d}-{d % 100:02d}"


def _version_section(e: dict) -> list[str]:
    r, rows, rates = e["split"], e["rows"], e["rates"]
    span = {"train": "train", "valid": "valid", "test": "test", "random_test": "test"}
    lines = [
        f"## KuaiRand-{e['version']}",
        "",
        "| Set | Days | Exposures | Click | Long view | Like |",
        "|---|---|---|---|---|---|",
    ]
    for name, part in span.items():
        lo, hi = r[part]
        what = "random exposures" if name == "random_test" else "standard exposures"
        lines.append(
            f"| {name} ({what}) | {_day(lo)} .. {_day(hi)} | {rows[name]:,} | "
            + " | ".join(f"{rates[name][label]:.1%}" for label in kr.LABELS)
            + " |"
        )
    if o := e.get("overlap"):
        lines += [
            "",
            f"Random exposures also in the standard log (prepare.json, all days): "
            f"{o['same_key']:,} of {o['random_rows']:,} with the same user, video and time; "
            f"{o['same_user_video']:,} with the same user and video "
            f"({o['same_user_video_before']:,} shown in the standard log before).",
        ]
    if e["version"] == "1K":
        lines += [
            "",
            f"The random test set of 1K is small ({rows['random_test']:,} exposures, design "
            "§24.2): its numbers are reported as they are, the conclusions wait for 27K "
            "(`deep_ranker_scale.md`).",
        ]
    s = e["settings"]
    lines += [
        "",
        "Settings chosen on valid by log loss:",
        "",
        "| Label | Historical rate: a, b | Logistic regression: C | LightGBM: rounds |",
        "|---|---|---|---|",
    ]
    for label in kr.LABELS:
        h, lr, gb = s[label]["hist"], s[label]["lr"], s[label]["lgbm"]
        lines.append(f"| {LABEL_NAMES[label]} | {h['a']:g}, {h['b']:g} | {lr['C']:g} | {gb['rounds']} |")  # fmt: skip
    d = s["lr_design"]
    flags = d["missing_flags"]
    lines += [
        "",
        f"Logistic regression columns: {d['numeric']} numeric (standardized), "
        + (f"{len(flags)} missing flags ({', '.join(flags)}), " if flags else "no missing flags, ")
        + f"{sum(d['one_hot'].values())} one-hot columns of {len(d['one_hot'])} categories; "
        f"left out (one code in train, or more than {LR_MAX_CATEGORIES}): "
        f"{', '.join(d['left_out']) or 'none'}.",
    ]
    for label in kr.LABELS:
        lines += ["", f"### {LABEL_NAMES[label]}"]
        for s_name, s_title in EVAL_SETS.items():
            res = e["results"][s_name][label]
            means = ", ".join(f"{name} {res['models'][m]['mean_p']:.2%}" for m, name in MODELS.items())  # fmt: skip
            lines += [
                "",
                f"{s_title}: {res['rows']:,} exposures of {res['users']:,} users, "
                f"{res['positives']:,} positive ({res['positives'] / res['rows']:.2%}); "
                f"mean prediction: {means}.",
                "",
                *_table(res),
            ]
    return lines


def render(evals: list[dict]) -> str:
    lines = [
        "# Deep multi-task ranker: the baselines",
        "",
        "<!-- Generated by `make kuairand-baselines` (ml/deep_ranker/baselines.py). Do not edit by hand. -->",  # fmt: skip
        "",
        "Stage 2 of design §24.5: three baselines, one model per label, on KuaiRand (design §24.2). "
        "Each is fit on the standard exposures of the train days, its settings are chosen on the "
        "valid days by log loss, and it is scored once on the test days' standard exposures and "
        "on their random exposures (the set without the recommender's exposure bias).",
        "",
        "- **Historical rate**: the video's rate of the label on the days before the exposure, "
        "smoothed towards the user's rate, itself smoothed towards the history days' rate.",
        "- **Logistic regression** and **LightGBM**: the features of `ml/deep_ranker/features.py`: "
        "the exposure's tab, hour and video length; the user's and the video's table columns; the "
        "user's and the video's exposures and rates of each label on the days before.",
        "",
        "Metrics (`ml/deep_ranker/metrics.py`): AUC; GAUC, the users' AUCs weighted by their "
        "exposures (users with both labels); log loss; ECE over 10 bins of equal mass; NDCG@10 "
        "per (user, day) with a positive. 95% intervals resample users (B = 1000); the "
        f"differences are paired, minus {MODELS[REFERENCE]}. Lower is better for log loss and ECE. "
        "ECE has no interval: it sums absolute values, which resampling inflates, so its "
        "bootstrap distribution sits mostly above the estimate (design §19).",
    ]
    for e in evals:
        lines += ["", *_version_section(e)]
    return "\n".join(lines) + "\n"


def write_report(
    out: Path = OUT, report: Path = REPORT, prepared_root: Path = paths.KUAIRAND_PREPARED
) -> None:
    evals = [json.loads((out / v / "eval.json").read_text()) for v in kr.VERSIONS if (out / v / "eval.json").exists()]  # fmt: skip
    for e in evals:  # eval.json written before it carried the overlap: prepare.json's
        pj = prepared_root / kr.VERSIONS[e["version"]].directory / "prepare.json"
        if "overlap" not in e and pj.exists():
            e["overlap"] = json.loads(pj.read_text()).get("overlap")
    if not evals:
        raise SystemExit(f"no eval.json under {out}: run `make kuairand-baselines` first")
    report.write_text(render(evals))
    print(f"report    {report}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--version", choices=list(kr.VERSIONS), default="1K")
    p.add_argument("--report", action="store_true", help="only re-render the report")
    args = p.parse_args(argv)
    if args.report:
        write_report()
    else:
        run(args.version)


if __name__ == "__main__":
    main()
