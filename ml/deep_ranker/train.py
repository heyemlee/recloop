"""Stage 3 of the deep multi-task ranker (design §24.5): the network of ml.deep_ranker.model, block
by block, on a prepared KuaiRand version (1K, on the Mac's GPU) -> artifacts/deep_ranker/deep/
<version>/ (eval.json, and the test sets' predictions in predictions.parquet) and
docs/results/deep_ranker_ablation.md.

Rows and features are stage 2's (baselines.parts, ml.deep_ranker.features), in the same order:
LightGBM's stored predictions (stage 2's predictions.parquet, whose rows must match) are scored
next to every model and paired with it.

  inputs       each category of features.CATEGORICAL (a code not in train reads as missing),
               NUMERIC as logistic regression reads it (baselines.LRDesign: standardized on
               train, missing flags), the user (the users of train), the video (videos with at
               least MIN_VIDEO_COUNT standard exposures before the valid days; the others share
               one index) and, for target attention, the user's last features.SEQ_LEN clicked
               videos before the exposure's day and their tags (features.Clicks)
  training     Adam (LR) on batches of BATCH: the tasks' log losses summed with the
               configuration's weights. CHECKS_PER_EPOCH times an epoch the valid log loss,
               weighted the same way, keeps the best check's parameters; a check without a
               better one multiplies the learning rate by LR_DECAY, and training ends after
               PATIENCE such checks in a row or MAX_EPOCHS
  ablation     mlp -> dcn (+ cross layers) -> din (+ target attention) -> mmoe (the shared bottom
               becomes MMoE): the three tasks, equal weights
  seesaw       din's network trained on each task alone (single), and mmoe with one task's
               weight UP_WEIGHT (the others 1)
  seeds        every configuration is trained with each of SEEDS; the first seed's models are
               scored with intervals, all seeds' point values give the spread across seeds
  calibration  Platt scaling of mmoe's scores per task (a logistic regression on the logit) fit
               on valid, for both test sets, or on random_valid, for random_test

Training on the GPU (MPS) is not bitwise repeatable, so a re-run gives other numbers within the
spread across seeds; on the CPU the same data gives the same eval.json (except the seconds). The
report is rendered from eval.json alone.

Usage: python -m ml.deep_ranker.train [--version 1K] [--device mps|cpu] [--report]   (--report
only re-renders docs/results/deep_ranker_ablation.md from the eval.json files)
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.special import expit

from ml import paths
from ml.deep_ranker import baselines as bl
from ml.deep_ranker import features as ft
from ml.deep_ranker import kuairand as kr
from ml.deep_ranker import metrics as mt
from ml.deep_ranker import model as md
from ml.deep_ranker import split as sp

OUT = paths.ARTIFACTS / "deep_ranker" / "deep"
REPORT = paths.RESULTS / "deep_ranker_ablation.md"
SEEDS = (20261106, 20261107, 20261108)
BATCH = 4096
EVAL_BATCH = 16384
LR = 1e-3
LR_DECAY = 0.5  # the learning rate's factor after a check without a better valid log loss
CHECKS_PER_EPOCH = 4  # valid log loss checks per epoch
MAX_EPOCHS = 8
PATIENCE = 4  # checks without a better valid log loss
MIN_VIDEO_COUNT = 100
UP_WEIGHT = 5.0
SETS = {**bl.SETS, "random_valid": ("random", "valid")}
EVAL_SETS = bl.EVAL_SETS
TASKS = kr.LABELS
TAG = ft.CATEGORICAL.index("tag")
ABLATION = {  # each step adds one block to the step before
    "mlp": md.Config(TASKS),
    "dcn": md.Config(TASKS, cross=True),
    "din": md.Config(TASKS, cross=True, attention=True),
    "mmoe": md.Config(TASKS, cross=True, attention=True, mmoe=True),
}
STEPS = tuple(ABLATION)
FINAL = "mmoe"
UPS = tuple(f"up_{t}" for t in TASKS)
CONFIGS = {  # name: (network, loss weights)
    **{name: (cfg, (1.0,) * len(TASKS)) for name, cfg in ABLATION.items()},
    **{f"single_{t}": (md.Config((t,), cross=True, attention=True), (1.0,)) for t in TASKS},
    **{
        f"up_{t}": (ABLATION[FINAL], tuple(UP_WEIGHT if u == t else 1.0 for u in TASKS))
        for t in TASKS
    },
}


def _index(codes: np.ndarray, v: np.ndarray) -> np.ndarray:
    """1 + the position of v in the sorted codes; 0 where v is not one of them."""
    pos = np.searchsorted(codes, v)
    hit = codes[np.minimum(pos, len(codes) - 1)] == v
    return np.where(hit, pos + 1, 0).astype(np.int32)


@dataclass
class Rows:
    """One set as the network reads it."""

    cats: np.ndarray  # (n, fields) int32
    num: np.ndarray  # (n, numeric) float32
    user: np.ndarray  # (n,) int32
    video: np.ndarray  # (n,) int32
    uid: np.ndarray  # user ids: the click sequences and the evaluation's users
    day: np.ndarray  # features.days
    y: np.ndarray  # (n, labels) float32

    def __len__(self) -> int:
        return len(self.y)


class Encoder:
    """The network's inputs, with train's vocabularies."""

    def __init__(self, train: pd.DataFrame, tab: ft.Tables, hist: ft.History, valid_first: int):
        self.design = bl.LRDesign(train)
        self.codes = []
        for c in ft.CATEGORICAL:
            v = np.unique(train[c].to_numpy())
            self.codes.append(v[v >= 0])
        self.users = np.unique(train["user_id"].to_numpy())
        n = int(max(tab.videos.index.max(), hist.clicks.videos.max())) + 1
        ids = np.arange(n)
        seen = hist.videos.before(ids, np.full(n, ft.days(np.array([valid_first]))[0]))[:, 0]
        vocab = ids[seen >= MIN_VIDEO_COUNT]
        self.video_index = np.ones(n, np.int32)  # 1 = outside the vocabulary, 0 = padding
        self.video_index[vocab] = np.arange(2, len(vocab) + 2)
        self.video_tag = np.zeros(n, np.int32)
        self.video_tag[tab.videos.index.to_numpy()] = _index(self.codes[TAG], tab.videos["tag"].to_numpy())  # fmt: skip
        self.clicks = hist.clicks
        self.sizes = md.Sizes(
            fields=tuple(len(c) + 1 for c in self.codes),
            users=len(self.users) + 1,
            videos=len(vocab) + 2,
            tags=len(self.codes[TAG]) + 1,
            numeric=len(ft.NUMERIC) + len(self.design.flags),
        )

    def describe(self) -> dict:
        return {
            "fields": len(self.codes),
            "codes": int(sum(len(c) for c in self.codes)),
            "numeric": self.sizes.numeric,
            "users": len(self.users),
            "videos": self.sizes.videos - 2,
            "tags": self.sizes.tags - 1,
            "min_video_count": MIN_VIDEO_COUNT,
            "seq_len": ft.SEQ_LEN,
        }

    def rows(self, df: pd.DataFrame) -> Rows:
        v = df["video_id"].to_numpy()
        known = v < len(self.video_index)
        cats = [_index(c, df[f].to_numpy()) for f, c in zip(ft.CATEGORICAL, self.codes, strict=True)]  # fmt: skip
        return Rows(
            cats=np.stack(cats, 1),
            num=self.design.numeric(df).astype(np.float32),
            user=_index(self.users, df["user_id"].to_numpy()),
            video=np.where(known, self.video_index[np.where(known, v, 0)], 1).astype(np.int32),
            uid=df["user_id"].to_numpy(),
            day=ft.days(df["date"].to_numpy()),
            y=df[list(kr.LABELS)].to_numpy(np.float32),
        )

    def batch(self, r: Rows, i: np.ndarray, attention: bool, device) -> dict[str, torch.Tensor]:
        b = {"cats": r.cats[i], "num": r.num[i], "user": r.user[i], "video": r.video[i]}
        if attention:
            raw = self.clicks.before(r.uid[i], r.day[i])  # -1 = no click
            b["tag"] = r.cats[i, TAG]
            b["seq_video"] = np.where(raw >= 0, self.video_index[raw], 0)
            b["seq_tag"] = np.where(raw >= 0, self.video_tag[raw], 0)
        return {k: torch.from_numpy(v).to(device) for k, v in b.items()}


@torch.no_grad()
def predict(model: md.Ranker, enc: Encoder, r: Rows, device) -> np.ndarray:
    """(n, tasks) predicted probabilities, float32."""
    model.eval()
    out = []
    for s in range(0, len(r), EVAL_BATCH):
        i = np.arange(s, min(s + EVAL_BATCH, len(r)))
        out.append(torch.sigmoid(model(enc.batch(r, i, model.cfg.attention, device))).cpu())
    return torch.cat(out).numpy()


def fit(name: str, seed: int, enc: Encoder, data: dict[str, Rows], device) -> tuple[md.Ranker, dict]:  # fmt: skip
    cfg, weights = CONFIGS[name]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = md.Ranker(cfg, enc.sizes).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=LR_DECAY, patience=0)
    cols = [kr.LABELS.index(t) for t in cfg.tasks]
    w = torch.tensor(weights, device=device)
    train, valid = data["train"], data["valid"]
    steps = -(-len(train) // BATCH)
    ends = {round(steps * (c + 1) / CHECKS_PER_EPOCH) for c in range(CHECKS_PER_EPOCH)}
    best, best_at, state, checks = np.inf, 0, None, []
    t0, total, rows = time.monotonic(), torch.zeros((), device=device), 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(train))
        for k in range(steps):
            model.train()
            i = order[k * BATCH : (k + 1) * BATCH]
            y = torch.from_numpy(train.y[i][:, cols]).to(device)
            logits = model(enc.batch(train, i, cfg.attention, device))
            loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none").mean(0) * w).sum()  # fmt: skip
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, rows = total + loss.detach() * len(i), rows + len(i)
            if k + 1 not in ends:
                continue
            p = predict(model, enc, valid, device)
            v = sum(wt * mt.logloss(valid.y[:, c], p[:, j]) for j, (c, wt) in enumerate(zip(cols, weights, strict=True)))  # fmt: skip
            checks.append({"epoch": round(epoch + (k + 1) / steps, 2), "train_loss": float(total) / rows, "valid_loss": v, "seconds": round(time.monotonic() - t0, 1)})  # fmt: skip
            total, rows = torch.zeros((), device=device), 0
            sched.step(v)
            print(f"{name:16} seed {seed} epoch {checks[-1]['epoch']:4.2f}: train {checks[-1]['train_loss']:.5f}, valid {v:.5f} ({checks[-1]['seconds']:.0f} s)", flush=True)  # fmt: skip
            if v < best:
                best, best_at = v, len(checks) - 1
                state = {k: t.detach().cpu().clone() for k, t in model.state_dict().items()}
            elif len(checks) - 1 - best_at >= PATIENCE:
                model.load_state_dict(state)
                return model, {"best_epoch": checks[best_at]["epoch"], "checks": checks}
    model.load_state_dict(state)
    return model, {"best_epoch": checks[best_at]["epoch"], "checks": checks}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), mt.EPS, 1 - mt.EPS)
    return np.log(p) - np.log1p(-p)


def platt(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """a, b of sigmoid(a logit(p) + b): the unpenalized logistic regression of y on logit(p)."""
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression(C=np.inf).fit(_logit(p)[:, None], y)
    return {"a": float(m.coef_[0, 0]), "b": float(m.intercept_[0])}


def calibrate(p: np.ndarray, c: dict[str, float]) -> np.ndarray:
    return expit(c["a"] * _logit(p) + c["b"]).astype(np.float32)


def _stored(path: Path, frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    """LightGBM's predictions of stage 2, per set and label; its rows must be these rows."""
    if not path.exists():
        raise SystemExit(f"{path} is missing: run `make kuairand-baselines` first")
    stored = pd.read_parquet(path)
    keys = ["user_id", "video_id", "date", *kr.LABELS]
    out = {}
    for s in EVAL_SETS:
        q, df = stored[stored["set"] == s], frames[s]
        if len(q) != len(df) or any((q[k].to_numpy() != df[k].to_numpy()).any() for k in keys):
            raise SystemExit(f"{path}: its {s} rows are not these rows: re-run `make kuairand-baselines`")  # fmt: skip
        out[s] = {t: q[f"{bl.REFERENCE}_{t}"].to_numpy() for t in TASKS}
    return out


def _pairs(calibrated: list[str]) -> list[tuple[str, str]]:
    return [
        *zip(STEPS[1:], STEPS[:-1], strict=True),  # the step before
        *((m, bl.REFERENCE) for m in STEPS),
        *((m, "single") for m in ("din", FINAL, *UPS)),  # the seesaw
        *((c, FINAL) for c in calibrated),
    ]


def run(
    version: str,
    split: sp.Split | None = None,
    prepared_root: Path = paths.KUAIRAND_PREPARED,
    baselines_root: Path = bl.OUT,
    out_root: Path = OUT,
    report_path: Path = REPORT,
    device: str | None = None,
) -> dict:
    t0 = time.monotonic()
    device = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    split = split or sp.Split()
    prepared = prepared_root / kr.VERSIONS[version].directory
    if not (prepared / "prepare.json").exists():
        raise SystemExit(f"{prepared} is not prepared: run `make kuairand-prepare KUAIRAND={version}`")  # fmt: skip
    frames, tab, hist = bl.parts(prepared, split, SETS)
    lgbm = _stored(baselines_root / version / "predictions.parquet", frames)
    enc = Encoder(frames["train"], tab, hist, split.ranges()["valid"][0])
    data = {s: enc.rows(df) for s, df in frames.items()}
    keys = {s: frames[s][["user_id", "video_id", "date"]] for s in EVAL_SETS}
    del frames, tab
    print("rows      " + ", ".join(f"{k} {len(v):,}" for k, v in data.items()), flush=True)
    print(f"inputs    {enc.describe()}; device {device}", flush=True)

    preds, runs, params = {}, {}, {}
    spread = {s: {t: {} for t in TASKS} for s in EVAL_SETS}
    for name, (cfg, _) in CONFIGS.items():
        key = "single" if name.startswith("single_") else name
        runs[name] = []
        for seed in SEEDS:
            t1 = time.monotonic()
            model, log = fit(name, seed, enc, data, device)
            p = {s: predict(model, enc, data[s], device) for s in ("valid", "random_valid", *EVAL_SETS)}  # fmt: skip
            runs[name].append({"seed": seed, **log, "seconds": round(time.monotonic() - t1, 1)})
            for s in EVAL_SETS:
                r = data[s]
                for j, t in enumerate(cfg.tasks):
                    v = mt.values(r.y[:, TASKS.index(t)], r.uid, r.day, p[s][:, j])
                    for m in mt.METRICS:
                        spread[s][t].setdefault(key, {}).setdefault(m, []).append(v[m])
            if seed == SEEDS[0]:
                preds[name] = p
                params[name] = sum(x.numel() for x in model.parameters())
            del model

    cal = {
        t: {c: platt(data[c].y[:, j], preds[FINAL][c][:, j]) for c in ("valid", "random_valid")}
        for j, t in enumerate(TASKS)
    }
    results, columns = {}, {}
    for s in EVAL_SETS:
        r, results[s] = data[s], {}
        sources = ("valid", "random_valid") if s == "random_test" else ("valid",)
        for j, t in enumerate(TASKS):
            p = {
                bl.REFERENCE: lgbm[s][t],
                **{m: preds[m][s][:, j] for m in STEPS},
                "single": preds[f"single_{t}"][s][:, 0],
                **{m: preds[m][s][:, j] for m in UPS},
            }
            for c in sources:
                p[f"platt_{c}"] = calibrate(p[FINAL], cal[t][c])
            results[s][t] = mt.evaluate(r.y[:, j], r.uid, r.day, p, _pairs([f"platt_{c}" for c in sources]))  # fmt: skip
            columns[s, t] = {m: v for m, v in p.items() if m != bl.REFERENCE}
        print(f"evaluated {s}", flush=True)

    out = out_root / version
    out.mkdir(parents=True, exist_ok=True)
    frames_out = []
    for s in EVAL_SETS:
        df = keys[s].copy()
        df.insert(0, "set", s)
        for j, t in enumerate(TASKS):
            df[t] = data[s].y[:, j].astype(np.int8)
        for (s2, t), cols in columns.items():
            if s2 == s:
                for m, v in cols.items():
                    df[f"{m}_{t}"] = v
        frames_out.append(df)
    pd.concat(frames_out, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)

    report = {
        "version": version,
        "device": device.type,
        "torch": torch.__version__,
        "split": split.ranges(),
        "rows": {s: len(r) for s, r in data.items()},
        "rates": {
            s: dict(zip(TASKS, map(float, r.y.mean(0)), strict=True)) for s, r in data.items()
        },
        "inputs": enc.describe(),
        "settings": {
            "seeds": list(SEEDS),
            "batch": BATCH,
            "lr": LR,
            "lr_decay": LR_DECAY,
            "checks_per_epoch": CHECKS_PER_EPOCH,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "min_video_count": MIN_VIDEO_COUNT,
            "up_weight": UP_WEIGHT,
            "network": {
                "field_dim": md.FIELD_DIM,
                "user_dim": md.USER_DIM,
                "video_dim": md.VIDEO_DIM,
                "tag_dim": md.TAG_DIM,
                "hidden": list(md.HIDDEN),
                "tower": md.TOWER,
                "experts": md.EXPERTS,
                "cross_layers": md.CROSS_LAYERS,
                "attention_hidden": md.ATTENTION_HIDDEN,
            },
        },
        "configs": {
            name: {
                "tasks": list(cfg.tasks),
                "cross": cfg.cross,
                "attention": cfg.attention,
                "mmoe": cfg.mmoe,
                "weights": list(w),
                "parameters": params[name],
            }
            for name, (cfg, w) in CONFIGS.items()
        },
        "runs": runs,
        "calibration": cal,
        "results": results,
        "seeds": spread,
        "seconds": round(time.monotonic() - t0, 1),
    }
    (out / "eval.json").write_text(json.dumps(report, indent=1) + "\n")
    print(f"wrote     {out / 'eval.json'}")
    write_report(out_root, report_path)
    return report


# --- the report ----------------------------------------------------------------------------

NAMES = {"lgbm": "LightGBM", "mlp": "Embeddings + MLP", "dcn": "+ DCN-v2", "din": "+ target attention", "mmoe": "+ MMoE"}  # fmt: skip
SHORT = {"is_click": "click", "long_view": "long view", "is_like": "like"}
SEESAW_METRICS = ("auc", "gauc", "logloss")
CALIBRATION = {FINAL: "Raw", "platt_valid": "Platt on valid", "platt_random_valid": "Platt on random valid"}  # fmt: skip


def _seesaw_name(m: str, up: float) -> str:
    if m.startswith("up_"):
        return f"MMoE, {SHORT[m[3:]]} weight {up:g}"
    return {"din": "Shared bottom", FINAL: "MMoE", "single": "Single task"}[m]


def _config_name(name: str, up: float) -> str:
    return NAMES.get(name) or _seesaw_name(name, up)


def _metric_row(name: str, cells: list[str]) -> str:
    return f"| {name} | " + " | ".join(cells) + " |"


def _ablation(res: dict) -> list[str]:
    ms = res["models"]
    lines = [_metric_row("Model", list(bl.METRIC_NAMES.values())), "|---|" + "---|" * len(bl.METRIC_NAMES)]  # fmt: skip
    for m in (bl.REFERENCE, *STEPS):
        lines.append(_metric_row(NAMES[m], [bl._value(ms[m][k], k) for k in bl.METRIC_NAMES]))
    for m, ref in _pairs([])[: 2 * len(STEPS) - 1]:
        what = "the step before" if ref != bl.REFERENCE else NAMES[ref]
        d = ms[m][f"minus_{ref}"]
        lines.append(_metric_row(f"{NAMES[m]} − {what}", [bl._diff(d[k], k) for k in bl.METRIC_NAMES]))  # fmt: skip
    return lines


def _set_line(title: str, res: dict, models: tuple[str, ...], names) -> str:
    means = ", ".join(f"{names(m)} {res['models'][m]['mean_p']:.2%}" for m in models)
    return (
        f"{title}: {res['rows']:,} exposures of {res['users']:,} users, {res['positives']:,} "
        f"positive ({res['positives'] / res['rows']:.2%}); mean prediction: {means}."
    )


def _seeds(e: dict, s: str) -> list[str]:
    up = e["settings"]["up_weight"]
    sp_ = e["seeds"][s]
    head = [f"{bl.LABEL_NAMES[t].split(' (')[0]} {bl.METRIC_NAMES[m]}" for t in TASKS for m in SEESAW_METRICS]  # fmt: skip
    lines = [_metric_row("Configuration", head), "|---|" + "---|" * len(head)]
    for m in (*STEPS, "single", *UPS):
        cells = [f"{max(sp_[t][m][k]) - min(sp_[t][m][k]):.4f}" for t in TASKS for k in SEESAW_METRICS]  # fmt: skip
        lines.append(_metric_row(_config_name(m, up), cells))
    return lines


def _seesaw(e: dict, s: str, metric: str) -> list[str]:
    up = e["settings"]["up_weight"]
    res = e["results"][s]
    labels = [bl.LABEL_NAMES[t] for t in TASKS]
    lines = [
        _metric_row(bl.METRIC_NAMES[metric], labels),
        "|---|" + "---|" * len(TASKS),
        _metric_row(
            "Single task", [bl._value(res[t]["models"]["single"][metric], metric) for t in TASKS]
        ),
    ]
    for m in ("din", FINAL, *UPS):
        cells = [bl._diff(res[t]["models"][m]["minus_single"][metric], metric) for t in TASKS]
        lines.append(_metric_row(f"{_seesaw_name(m, up)} − single task", cells))
    return lines


def _calibration(e: dict, s: str) -> list[str]:
    res = e["results"][s]
    lines = [
        "| Label | Scores | Mean prediction | ECE | Log loss | Log loss − raw |",
        "|---|---|---|---|---|---|",
    ]
    for t in TASKS:
        ms = res[t]["models"]
        for m, name in CALIBRATION.items():
            if m in ms:
                diff = bl._diff(ms[m][f"minus_{FINAL}"]["logloss"], "logloss") if m != FINAL else ""
                lines.append(
                    f"| {bl.LABEL_NAMES[t]} | {name} | {ms[m]['mean_p']:.2%} (observed "
                    f"{res[t]['positives'] / res[t]['rows']:.2%}) | {bl._value(ms[m]['ece'], 'ece')} | "
                    f"{bl._value(ms[m]['logloss'], 'logloss')} | {diff} |"
                )
    return lines


def _version_section(e: dict) -> list[str]:
    st, net, inp, up = e["settings"], e["settings"]["network"], e["inputs"], e["settings"]["up_weight"]  # fmt: skip
    r, rows = e["split"], e["rows"]
    span = {"train": "train", "valid": "valid", "random_valid": "valid", "test": "test", "random_test": "test"}  # fmt: skip
    minutes = sum(x["seconds"] for runs in e["runs"].values() for x in runs) / 60
    lines = [
        f"## KuaiRand-{e['version']}",
        "",
        "| Set | Days | Exposures | Click | Long view | Like |",
        "|---|---|---|---|---|---|",
    ]
    for name, part in span.items():
        lo, hi = r[part]
        what = "random exposures" if name.startswith("random") else "standard exposures"
        lines.append(
            f"| {name} ({what}) | {bl._day(lo)} .. {bl._day(hi)} | {rows[name]:,} | "
            + " | ".join(f"{e['rates'][name][t]:.1%}" for t in TASKS)
            + " |"
        )
    lines += [
        "",
        f"Inputs: {inp['fields']} categories ({inp['codes']:,} codes seen in train), "
        f"{inp['numeric']} numeric columns, {inp['users']:,} users, {inp['videos']:,} videos with "
        f"at least {inp['min_video_count']} standard exposures before the valid days (the others "
        f"share one index), the user's last {inp['seq_len']} clicked videos and {inp['tags']:,} "
        f"tags. Embeddings: {net['field_dim']} per category, {net['user_dim']} for the user, "
        f"{net['video_dim']} for the video, {net['tag_dim']} for the tag; bottom MLP "
        f"{' → '.join(map(str, net['hidden']))}, towers {net['tower']} → 1, "
        f"{net['cross_layers']} cross layers, {net['experts']} experts, an attention MLP of "
        f"{net['attention_hidden']}. Adam at {st['lr']:g}, batches of {st['batch']:,}; the valid "
        f"log loss is checked {st['checks_per_epoch']} times an epoch, the best check's "
        f"parameters are kept, a check without a better one multiplies the learning rate by "
        f"{st['lr_decay']:g}, training stops after {st['patience']} such checks in a row or "
        f"{st['max_epochs']} epochs; seeds {', '.join(map(str, st['seeds']))}; trained on {e['device']} (torch "
        f"{e['torch']}), {minutes:.0f} minutes in all.",
        "",
        "| Configuration | Tasks | Loss weights | Parameters | Best check's epoch per seed | Its valid loss (weighted sum) | Minutes per seed |",  # fmt: skip
        "|---|---|---|---|---|---|---|",
    ]
    for name, c in e["configs"].items():
        runs = e["runs"][name]
        label = _config_name(name, up) if not name.startswith("single_") else f"Single task ({SHORT[c['tasks'][0]]})"  # fmt: skip
        lines.append(
            f"| {label} | {', '.join(SHORT[t] for t in c['tasks'])} | "
            f"{', '.join(f'{w:g}' for w in c['weights'])} | {c['parameters']:,} | "
            f"{', '.join(f'{x["best_epoch"]:g}' for x in runs)} | "
            f"{', '.join(f'{min(c["valid_loss"] for c in x["checks"]):.4f}' for x in runs)} | "
            f"{', '.join(f'{x["seconds"] / 60:.1f}' for x in runs)} |"
        )
    lines += [
        "",
        "### Ablation",
        "",
        "Each step adds one block to the step before; all four predict the three labels with "
        "equal loss weights. The first seed's models; differences are paired, the model minus the "
        "step before or minus LightGBM.",
    ]
    for t in TASKS:
        lines += ["", f"#### {bl.LABEL_NAMES[t]}"]
        for s, title in EVAL_SETS.items():
            res = e["results"][s][t]
            lines += ["", _set_line(title, res, (bl.REFERENCE, *STEPS), NAMES.get), "", *_ablation(res)]  # fmt: skip
    lines += [
        "",
        "### Across seeds",
        "",
        f"Max − min of each metric over the {len(st['seeds'])} seeds: how far a re-run moves it.",
    ]
    for s, title in EVAL_SETS.items():
        lines += ["", f"{title}:", "", *_seeds(e, s)]
    lines += [
        "",
        "### Task weights and the seesaw",
        "",
        "Single task: the network with cross layers and target attention, one shared bottom, "
        "trained on one label alone. Shared bottom: the same network on the three labels (the "
        f"ablation's third step); MMoE: the ablation's last step; then MMoE with one label's loss "
        f"weight {up:g} (the others 1). Each multi-task model minus the single-task model of the "
        "label, paired (first seeds). A model that gains on one label and loses on another shows "
        "the seesaw (PLE, Tang et al. 2020).",
    ]
    for s, title in EVAL_SETS.items():
        for metric in SEESAW_METRICS:
            lines += ["", f"{title}, {bl.METRIC_NAMES[metric]}:", "", *_seesaw(e, s, metric)]
    cal = e["calibration"]
    lines += [
        "",
        "### Calibration",
        "",
        "MMoE's scores (the ablation's last step, first seed) through Platt scaling: "
        "sigmoid(a · logit(p) + b), a logistic regression fit on the valid days' standard "
        "exposures (for both test sets) or on their random exposures (for the random test). It "
        "keeps the order of the scores, so AUC, GAUC and NDCG@10 do not change.",
        "",
        "| Label | Valid: a, b | Random valid: a, b |",
        "|---|---|---|",
    ]
    for t in TASKS:
        v, rv = cal[t]["valid"], cal[t]["random_valid"]
        lines.append(f"| {bl.LABEL_NAMES[t]} | {v['a']:.3f}, {v['b']:+.3f} | {rv['a']:.3f}, {rv['b']:+.3f} |")  # fmt: skip
    for s, title in EVAL_SETS.items():
        lines += ["", f"{title}:", "", *_calibration(e, s)]
    return lines


def render(evals: list[dict]) -> str:
    lines = [
        "# Deep multi-task ranker: ablation, task weights and calibration",
        "",
        "<!-- Generated by `make kuairand-deep` (ml/deep_ranker/train.py). Do not edit by hand. -->",  # fmt: skip
        "",
        "Stage 3 of design §24.5: the network of `ml/deep_ranker/model.py` (design §24.1) built up "
        "one block at a time on KuaiRand and compared with stage 2's baselines "
        "(`deep_ranker.md`) on the same rows: trained on the standard exposures of the train "
        "days, stopped and calibrated on the valid days, scored once on the test days' standard "
        "exposures and on their random exposures (the set without the recommender's exposure "
        "bias). LightGBM's numbers here are its stored predictions (float32), scored with every "
        "model and paired with them.",
        "",
        "- **Inputs**: stage 2's features (`ml/deep_ranker/features.py`): an embedding for each "
        "category, the numeric columns as logistic regression reads them (standardized, missing "
        "flags), the user's and the video's id embeddings, and for target attention the user's "
        "last clicked videos before the exposure's day.",
        "- **Blocks**: DCN-v2 (full-rank cross layers before the bottom; Wang et al. 2021), "
        "target attention (the candidate's video and tag attend over the clicked videos, DIN's "
        "activation unit with a softmax; Zhou et al. 2018), MMoE (expert MLPs mixed per task by a "
        "gate, in place of the shared bottom; Ma et al. 2018). Each task has its tower and logit.",
        "- **Training**: the labels' log losses summed with the loss weights; the valid log loss "
        "(weighted the same way), checked several times an epoch, picks the parameters kept. "
        "Every configuration is trained with several "
        "seeds: the first seed's models are scored with intervals, the spread over the seeds is "
        "how far a re-run moves a number. On the GPU (MPS) a run is not bitwise repeatable, so "
        "the spread includes that.",
        "",
        "Metrics as in stage 2 (`ml/deep_ranker/metrics.py`): 95% intervals resample users "
        "(B = 1000); lower is better for log loss and ECE; ECE has no interval (design §19). "
        "The intervals cover the sampling of users, not the training: a difference smaller than "
        "the spread across seeds may not survive a re-run. The random test set of 1K is small "
        "(design §24.2): its numbers are reported as they are, the conclusions wait for 27K.",
    ]
    for e in evals:
        lines += ["", *_version_section(e)]
    return "\n".join(lines) + "\n"


def write_report(out: Path = OUT, report: Path = REPORT) -> None:
    evals = [json.loads((out / v / "eval.json").read_text()) for v in kr.VERSIONS if (out / v / "eval.json").exists()]  # fmt: skip
    if not evals:
        raise SystemExit(f"no eval.json under {out}: run `make kuairand-deep` first")
    report.write_text(render(evals))
    print(f"report    {report}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--version", default="1K", choices=list(kr.VERSIONS))
    ap.add_argument("--device", choices=("mps", "cpu"), help="default: mps when torch sees it")
    ap.add_argument("--report", action="store_true", help="only re-render the report")
    a = ap.parse_args(argv)
    if a.report:
        write_report()
    else:
        run(a.version, device=a.device)


if __name__ == "__main__":
    main()
