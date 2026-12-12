"""M8's technical report (design §24.5, stage 6): the deep multi-task ranker on KuaiRand and the
store's single-task version on Office Products, from the results the stages wrote ->
docs/results/deep_ranker_report.md (`make deep-ranker-report`).

It computes nothing new. It reads artifacts/deep_ranker/{baselines,deep}/1K/eval.json and
artifacts/deep_ranker/scale/27K/{eval,latency}.json (stages 2-4 and 5's latency),
artifacts/eval/offline.json (`make eval`), artifacts/release/deep/drill.json (`make release-drill
RELEASE_NAME=deep`), artifacts/ab/deep/report.json (`make ab-report AB_TEST=deep`) and
artifacts/latency/deep/{old,new}.json (`make load-ladder`): the same files give the same bytes.
"""

from __future__ import annotations

import json

from loadtest import report as lt
from ml import paths
from ml.deep_ranker import baselines as bl
from ml.deep_ranker import metrics as mt
from ml.deep_ranker import train as tr

REPORT = paths.RESULTS / "deep_ranker_report.md"
_DR = paths.ARTIFACTS / "deep_ranker"
FILES = {
    "base": _DR / "baselines" / "1K" / "eval.json",
    "deep": _DR / "deep" / "1K" / "eval.json",
    "scale": _DR / "scale" / "27K" / "eval.json",
    "latency": _DR / "scale" / "27K" / "latency.json",
    "offline": paths.ARTIFACTS / "eval" / "offline.json",
    "release": paths.ARTIFACTS / "release" / "deep" / "drill.json",
    "ab": paths.ARTIFACTS / "ab" / "deep" / "report.json",
    "old": paths.ARTIFACTS / "latency" / "deep" / "old.json",
    "new": paths.ARTIFACTS / "latency" / "deep" / "new.json",
}
METRICS = ("auc", "gauc", "logloss", "ndcg@10")  # ECE has its own table
COLUMNS = ("hist", "lr", bl.REFERENCE, *tr.STEPS)  # the ablation's columns, left to right
NAMES = {**bl.MODELS, **tr.NAMES}
ADDING = {"dcn": "adding DCN-v2", "din": "adding target attention", "mmoe": "adding MMoE"}
MARK = {1: " ▲", -1: " ▼", 0: ""}
OFFICE = ("HR@3", "HR@5", "HR@10", "NDCG@3", "NDCG@5", "NDCG@10")


def _side(d: dict, metric: str) -> int:
    """+1 when a paired difference (first − second) says the first is better, its 95% interval
    clear of 0; -1 when it says worse; 0 when the interval includes 0."""
    lo, hi = d["ci95"]
    s = (lo > 0) - (hi < 0)
    return -s if metric in mt.LOWER_IS_BETTER else s


def _sides(res: dict, model: str, ref: str) -> dict[int, list[str]]:
    """The (label, metric) pairs of one set on which `model` − `ref` is better (1), worse (-1),
    neither (0)."""
    out: dict[int, list[str]] = {1: [], -1: [], 0: []}
    for t in tr.TASKS:
        for k in METRICS:
            name = "log loss" if k == "logloss" else bl.METRIC_NAMES[k]
            out[_side(res[t]["models"][model][f"minus_{ref}"][k], k)].append(f"{tr.SHORT[t]} {name}")  # fmt: skip
    return out


def _where(res: dict, model: str, ref: str) -> str:
    s = _sides(res, model, ref)
    parts = [f"{word} on {', '.join(s[k])}" for k, word in ((1, "better"), (-1, "worse")) if s[k]]
    n = len(s[0])
    if not parts:
        return f"no different on any of the {n} label-metric pairs (every 95% interval includes 0)"
    return "; ".join(parts) + {0: "", 1: "; no difference on the remaining one"}.get(n, f"; no difference on the other {n}")  # fmt: skip


def _tally(res: dict, model: str, ref: str) -> str:
    s = _sides(res, model, ref)
    return f"better on {len(s[1]) or 'none'} and worse on {len(s[-1]) or 'none'}"


def _ci(v: dict, signed: bool = False) -> str:
    """offline.json's {value, ci}."""
    f = "+.4f" if signed else ".4f"
    lo, hi = v["ci"]
    return f"{v['value']:{f}} [{lo:{f}}, {hi:{f}}]"


def _pci(x: list[float]) -> str:
    """A [diff, lo, hi] triple."""
    return f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"


def _head(name: str, cells: list[str]) -> list[str]:
    return [tr._metric_row(name, cells), "|---|" + "---|" * len(cells)]


def _metric_name(t: str, k: str) -> str:
    return f"{tr.SHORT[t].capitalize()} {bl.METRIC_NAMES[k]}"


def _ablation(base: dict, deep: dict, s: str) -> list[str]:
    """One set's ablation: every model's value (the best in bold; a deep step marked ▲ / ▼ when
    its paired difference with the column to its left is clear of 0) and MMoE − LightGBM."""
    lines = _head("Label, metric", [*(NAMES[m] for m in COLUMNS), "MMoE − LightGBM"])
    for t in tr.TASKS:
        ms = {**{m: base["results"][s][t]["models"][m] for m in ("hist", "lr")}, **deep["results"][s][t]["models"]}  # fmt: skip
        for k in METRICS:
            vals = [ms[m][k]["value"] for m in COLUMNS]
            best = (min if k in mt.LOWER_IS_BETTER else max)(vals)
            cells = []
            for i, (m, v) in enumerate(zip(COLUMNS, vals, strict=True)):
                mark = MARK[_side(ms[m][f"minus_{COLUMNS[i - 1]}"][k], k)] if m in tr.STEPS else ""
                cells.append((f"**{v:.4f}**" if v == best else f"{v:.4f}") + mark)
            cells.append(bl._diff(ms[tr.FINAL][f"minus_{bl.REFERENCE}"][k], k))
            lines.append(tr._metric_row(_metric_name(t, k), cells))
    return lines


def _scale(e: dict) -> list[str]:
    head = []
    for title in tr.EVAL_SETS.values():
        head += [f"{title}: LightGBM", f"{title}: MMoE", f"{title}: MMoE − LightGBM"]
    lines = _head("Label, metric", head)
    for t in tr.TASKS:
        for k in METRICS:
            cells = []
            for s in tr.EVAL_SETS:
                ms = e["results"][s][t]["models"]
                d = ms[tr.FINAL][f"minus_{bl.REFERENCE}"][k]
                cells += [f"{ms[bl.REFERENCE][k]['value']:.4f}", f"{ms[tr.FINAL][k]['value']:.4f}{MARK[_side(d, k)]}", bl._diff(d, k)]  # fmt: skip
            lines.append(tr._metric_row(_metric_name(t, k), cells))
    return lines


def _calibration(evals: dict[str, dict]) -> list[str]:
    lines = ["| Data | Set | Label | " + " | ".join(tr.CALIBRATION.values()) + " |",
             "|---|---|---|" + "---|" * len(tr.CALIBRATION)]  # fmt: skip
    for version, e in evals.items():
        for s, title in tr.EVAL_SETS.items():
            for t in tr.TASKS:
                ms = e["results"][s][t]["models"]
                cells = [f"{ms[m]['ece']['value']:.4f}" if m in ms else "–" for m in tr.CALIBRATION]
                lines.append(f"| KuaiRand-{version} | {title} | {bl.LABEL_NAMES[t]} | " + " | ".join(cells) + " |")  # fmt: skip
    return lines


def _ece(e: dict, s: str, m: str) -> str:
    ms = {t: e["results"][s][t]["models"] for t in tr.TASKS}
    return ", ".join(f"{tr.SHORT[t]} {ms[t][tr.FINAL]['ece']['value']:.4f} → {ms[t][m]['ece']['value']:.4f}" for t in tr.TASKS)  # fmt: skip


def _office(o: dict) -> list[str]:
    lr_, dp = o["models"]["LambdaRank"]["test"]["item"], o["models"]["Deep"]["test"]["item"]
    d = o["pairs"]["Deep - LambdaRank"]["item"]
    lines = _head("Metric (item rule)", ["LambdaRank", "Deep", "Deep − LambdaRank"])
    for k in OFFICE:
        lines.append(tr._metric_row(k, [_ci(lr_[k]), _ci(dp[k]), _ci(d[k], signed=True)]))
    return lines


def _ladder(old: dict, new: dict) -> dict:
    """Both ladders' SLO capacity; P99 (with − without) and the model server's CPU where both meet it."""
    a, b = lt.ladder_of(old), lt.ladder_of(new)
    ca, cb = lt.slo_capacity(a), lt.slo_capacity(b)
    both = [r for r in sorted(a) if r in b and r <= min(ca or 0, cb or 0)]
    dp = [b[r]["p99"] - a[r]["p99"] for r in both]
    prelim = [any("Preliminary" in x for x in lt.banner(d["meta"])) for d in (old, new)]
    top = both[-1] if both else None
    cpu = (a[top]["cpu"]["model-server"], b[top]["cpu"]["model-server"]) if top else None
    return {"a": ca, "b": cb, "rates": both, "p99": dp, "cpu": cpu, "prelim": prelim}


def _bench(e: dict) -> dict:
    b = {(x["world_size"], x["batch_per_process"]): x["samples_per_second"] for x in e["bench"]}
    n = e["train"]["settings"]["batch"]
    return {
        "batch": n,
        "at_batch": b[2, n // 2] / b[1, n],
        "per_gpu": {k: b[2, k] / b[1, k] for w, k in sorted(b) if w == 1 and (2, k) in b},
    }


def _cap(r: int | None) -> str:
    return f"{r:,}/s" if r else "no rate"


def _p99(dp: list[float]) -> str:
    lo, hi = min(dp), max(dp)
    if lo > 0:
        return f"{lo:.1f}-{hi:.1f} ms higher"
    if hi < 0:
        return f"{-hi:.1f}-{-lo:.1f} ms lower"
    return f"{lo:+.1f} to {hi:+.1f} ms apart"


def _load(lad: dict) -> str:
    text = f"The SLO (P99 ≤ 100 ms, ≤ 1 % degraded) holds up to {_cap(lad['a'])} without and {_cap(lad['b'])} with it"  # fmt: skip
    if lad["rates"]:
        r = lad["rates"]
        text += (
            f"; from {r[0]:,} to {r[-1]:,}/s P99 is {_p99(lad['p99'])} with it, and the model server's "
            f"CPU at {r[-1]:,}/s {lad['cpu'][1]:.0f} % against {lad['cpu'][0]:.0f} % without: the deep "
            "ranker scores every home-feed candidate on every cache miss"
        )
    n = sum(lad["prelim"])
    return text + {0: ".", 1: ". One ladder is marked preliminary (a busy machine).", 2: ". Both ladders ran on a busy machine and are marked preliminary."}[n]  # fmt: skip


def render(x: dict) -> str:
    base, deep, sc, lat, off = x["base"], x["deep"], x["scale"], x["latency"], x["offline"]
    rel, ab, aa = x["release"], x["ab"]["ab"], x["ab"]["aa"]
    t1, t27, r27 = deep["results"]["test"], sc["results"]["test"], sc["results"]["random_test"]
    s1 = _sides(t1, tr.FINAL, bl.REFERENCE)
    lad = _ladder(x["old"], x["new"])
    bench = _bench(sc)
    od, o_deep = off["pairs"]["Deep - LambdaRank"]["item"], off["deep"]
    seg = {k: off["segments"][k]["pairs"]["Deep - LambdaRank"]["NDCG@10"] for k in ("same_day", "later_day")}  # fmt: skip
    r300 = {r["threads"]: r for r in lat["rows"] if r["batch"] == 300}
    r1000 = {r["threads"]: r for r in lat["rows"] if r["batch"] == 1000}
    ctr, sp, rpm = ab["metrics"]["ctr"], ab["metrics"]["sponsored_ctr"], ab["rpm"]
    aa_ctr, aa_sp, aa_rpm = aa["metrics"]["ctr"], aa["metrics"]["sponsored_ctr"], aa["rpm"]
    srm = "passes" if aa["srm"]["ok"] and ab["srm"]["ok"] else "fails"
    can, sw, bad = rel["canary"], rel["switch"], rel["bad_vs_full_ctr"]
    failed = sum(p["failed_page_views"] for p in rel["phases"].values())
    views = sum(a["page_views"] for p in rel["phases"].values() for a in p["arms"].values())
    rows1, rows27, ref = deep["rows"], sc["rows"], sc["reference"]
    users = {v: e["results"]["test"][tr.TASKS[0]]["users"] for v, e in (("1K", deep), ("27K", sc))}
    span = {k: f"{bl._day(lo)} .. {bl._day(hi)}" for k, (lo, hi) in deep["split"].items()}
    rates = {s: ", ".join(f"{sc['rates'][s][t]:.1%}" for t in tr.TASKS) for s in ("test", "random_test")}  # fmt: skip

    lines = [
        "# Deep multi-task ranker (M8): technical report",
        "",
        "<!-- Generated by `make deep-ranker-report` (ml/deep_ranker/report.py) from the stages' results. Do not edit by hand. -->",  # fmt: skip
        "",
        "M8 (design §24) adds a deep ranker next to the store's LightGBM: DCN-v2 cross layers, target "
        "attention over the user's recent behaviour (DIN) and a multi-gate mixture of experts (MMoE) "
        "for several objectives. It is trained on two datasets. On **KuaiRand**, a short-video log whose "
        "every row is an exposure labelled with a click, a long view and a like, it is the multi-task "
        "model, built up block by block against three baselines, then trained at scale on two GPUs. On "
        "the store's **Office Products**, which has reviews only, it is a single-task re-ranker of the "
        "candidates LambdaRank re-ranks, and it goes through the store's release, A/B test and load "
        "test. Every number here comes from the stages' generated reports, linked in each section; "
        "none was measured on real users.",
        "",
        "## Results in brief",
        "",
        f"- **KuaiRand-1K, block by block** ([ablation](deep_ranker_ablation.md)): on the test set, of "
        f"the {len(tr.TASKS) * len(METRICS)} label-metric pairs, {ADDING['dcn']} to the MLP is "
        f"{_tally(t1, 'dcn', 'mlp')}, {ADDING['din']} {_tally(t1, 'din', 'dcn')}, {ADDING['mmoe']} "
        f"{_tally(t1, 'mmoe', 'din')}. The full network against LightGBM is "
        f"{_tally(t1, tr.FINAL, bl.REFERENCE)}"
        + (": on 1K's 1,000 users LightGBM keeps the lead." if s1[-1] and not s1[1] else "."),
        f"- **KuaiRand-27K, at scale** ([scale](deep_ranker_scale.md)): MMoE trained on all "
        f"{rows27['train']:,} train exposures against LightGBM on a tenth of them. On the test set MMoE "
        f"is {_where(t27, tr.FINAL, bl.REFERENCE)}. On the random test set (exposures the "
        f"recommender did not choose) it is {_where(r27, tr.FINAL, bl.REFERENCE)}.",
        f"- **Calibration** (MMoE, 27K): Platt scaling fit on the valid days' exposures takes the test "
        f"set's ECE {_ece(sc, 'test', 'platt_valid')}. A model fit on the recommender's exposures "
        f"over-predicts the random ones (click, long view, like: {rates['test']} on the test set, "
        f"{rates['random_test']} on the random one); there Platt on the valid days gives "
        f"{_ece(sc, 'random_test', 'platt_valid')}, Platt on the random valid exposures "
        f"{_ece(sc, 'random_test', 'platt_random_valid')}.",
        f"- **Two T4s**: {bench['at_batch']:.2f}× one T4's samples/s at the training's global batch "
        f"of {bench['batch']:,} ("
        + ", ".join(f"{v:.2f}× at {k:,} rows per GPU" for k, v in bench["per_gpu"].items())
        + "). The T4 has no NVLink: the gradients' all-reduce crosses PCIe every step.",
        f"- **Office Products, offline** ([offline](offline.md)): Deep − LambdaRank NDCG@10 "
        f"{_ci(od['NDCG@10'], signed=True)}, HR@10 {_ci(od['HR@10'], signed=True)} on the 4,866 "
        "test samples (item rule, paired).",
        f"- **Office Products, in the store** ([release](release_deep.md), [A/B](ab_deep.md), "
        f"[load](latency_deep.md)): the canary {'passed' if can['pass'] else 'failed'} its guardrails, "
        f"a bad release was rolled back, {failed} of {views:,} page views failed. SRM {srm} in the A/A "
        f"and the A/B (p = {aa['srm']['p']:.3f}, {ab['srm']['p']:.3f}); home-feed CTR deep − LightGBM "
        f"{_pci([ctr['diff'], *ctr['ci_delta']])}, p = {ctr['p']:.2f}. The SLO holds up to "
        f"{_cap(lad['b'])} with the deep ranker, {_cap(lad['a'])} without.",
        f"- **KuaiRand-27K's model on a CPU** ([latency](deep_ranker_scale.md#inference-latency)): "
        f"300 candidates in {r300[2]['p50_ms']:.2f} ms (P99 {r300[2]['p99_ms']:.2f}) on 2 threads, "
        f"{r300[1]['p50_ms']:.2f} ms (P99 {r300[1]['p99_ms']:.2f}) on 1.",
        "",
        "## 1. Data",
        "",
        "| | KuaiRand | Office Products (the store) |",
        "|---|---|---|",
        "| Source | Kuaishou's logs, 2022-04-08 .. 05-08 (Gao et al., CIKM 2022; CC BY 4.0) | Amazon Review "
        "Data (2018), MiniOneRec's preprocessing and split |",
        "| A row | an exposure: click (`is_click`), long view (`long_view`), like (`is_like`) | a review: "
        "the next reviewed item is the target |",
        "| Without exposure bias | the random exposures (`is_rand`): a test set of their own | none |",
        f"| Versions used | 1K ({users['1K']:,} test users; {rows1['train']:,} train exposures) for the "
        f"ablation; 27K ({users['27K']:,} test users; {rows27['train']:,}) at scale | 3,459 items, "
        "4,866 test samples |",
        "| Model | DCN-v2 + target attention + MMoE, three objectives | DCN-v2 + target attention, one "
        "objective, SASRec's item embeddings |",
        "| Served | no: offline, with an ONNX latency test | yes: a bundle through release and A/B |",
        "",
        f"KuaiRand is split by day: {span['history']} history only (behaviour sequences, counts), "
        f"train {span['train']}, valid {span['valid']}, test {span['test']}; random exposures are never "
        "trained on. Features are what is known at the exposure: the tab, the hour, the video's "
        "length, the user's and the video's table columns and their counts on the days before; never "
        "the exposure's outcomes or the month-long statistic files (they cover the test days). Metrics "
        "(`ml/deep_ranker/metrics.py`): AUC, GAUC (users' AUCs weighted by exposures), log loss, ECE "
        "(10 bins of equal mass) and NDCG@10 per (user, day); 95% intervals resample users (B = 1000) "
        "and differences are paired. Office Products follows `offline.md`'s protocol: HR and NDCG over "
        "all 3,459 items, user bootstrap.",
        "",
        "## 2. The network",
        "",
        "Each category, the user, the video and the tag have an embedding; the numeric columns enter "
        "as logistic regression reads them. DCN-v2's full-rank cross layers (Wang et al. 2021) model "
        "explicit feature crosses; target attention (Zhou et al. 2018) lets the candidate's video and "
        f"tag attend over the user's last {deep['inputs']['seq_len']} clicked videos before the "
        "exposure's day; MMoE (Ma et al. 2018) replaces the shared bottom with expert MLPs mixed per "
        "task by a gate; each task has a tower and a logit. The three labels' log losses are summed "
        "with equal weights; Adam, early stopping on the valid log loss checked several times an epoch. "
        "Parameters on 1K: "
        + ", ".join(f"{NAMES[m]} {deep['configs'][m]['parameters']:,}" for m in tr.STEPS)
        + f"; on 27K's vocabulary {sc['parameters']:,}.",
        "",
        "## 3. KuaiRand-1K: the ablation",
        "",
        "Each step adds one block to the step before. Bold: the best in the row; ▲ / ▼: a deep step "
        "better / worse than the column to its left (Embeddings + MLP: than LightGBM), its paired 95% "
        "interval clear of 0. Lower is better for log loss. The first of three seeds; the spread across "
        "seeds and every interval are in [deep_ranker_ablation.md](deep_ranker_ablation.md), the "
        "baselines in [deep_ranker.md](deep_ranker.md).",
    ]
    for s, title in tr.EVAL_SETS.items():
        r = deep["results"][s][tr.TASKS[0]]
        lines += ["", f"{title}: {r['rows']:,} exposures of {r['users']:,} users.", "", *_ablation(base, deep, s)]  # fmt: skip
    lines += [
        "",
        f"1K's random test set is small, as its intervals show; 27K's is "
        f"{rows27['random_test'] / rows1['random_test']:.0f} times larger.",
        "",
        "## 4. Several objectives: the seesaw",
        "",
        "The network with cross layers and target attention trained on one label alone (single task), "
        "against the multi-task models on the test set, paired. A multi-task model that gains on one "
        "label and loses on another shows the seesaw (Tang et al. 2020).",
        "",
        *tr._seesaw(deep, "test", "auc"),
        "",
        *tr._seesaw(deep, "test", "gauc"),
        "",
        "## 5. Calibration",
        "",
        "ECE of MMoE's scores, raw and through Platt scaling: a logistic regression on the logit, fit "
        "on the valid days' standard exposures or on their random exposures (for the random test set). "
        "It keeps the order: AUC, GAUC and NDCG@10 do not change.",
        "",
        *_calibration({"1K": deep, "27K": sc}),
        "",
        "## 6. KuaiRand-27K on two GPUs",
        "",
        "27K's logs go through Spark (the sample job's image), whose output equals stage 1's and "
        "stage 2's code on synthetic data, Pure and 1K; the train, valid and test days hold "
        f"{rows27['train'] + rows27['valid'] + rows27['test']:,} standard exposures. The encoded "
        "arrays are zipped on the Mac and trained with PyTorch DDP on Kaggle's two T4s: "
        f"{sc['train']['seconds'] / 60:.0f} min, the best check at epoch {sc['train']['best_epoch']:g}. "
        f"Videos with at least {sc['vocabulary']['min_video_count']} standard exposures before the "
        f"valid days keep their own embedding ({sc['vocabulary']['videos']:,} of "
        f"{sc['vocabulary']['ids']:,}), the others share one. LightGBM, with stage 2's settings and "
        f"one thread (it is built without OpenMP), is fit on a fixed tenth of the train rows in "
        f"{ref['seconds'] / 60:.0f} min; all of them would take about "
        f"{ref['seconds'] / ref['sample']['rate'] / 3600:.0f} h in proportion, and more memory than "
        f"the Mac's {lat['machine']['memory_gib']:.0f} GiB. One seed. ▲ / ▼: MMoE better / worse "
        "than LightGBM.",
        "",
        *_scale(sc),
        "",
        "## 7. The store's version: Office Products",
        "",
        "The deep ranker re-orders RRF's 300 candidates from LambdaRank's 10 features (standardised, "
        "a missing flag each), the candidate's item embedding and target attention over the history's "
        "items (SASRec's embeddings"
        + (", frozen" if o_deep["params"].get("freeze") else ", fine-tuned")
        + "), then DCN-v2's cross layers, an MLP and a tower; one target, the next item, trained with "
        "the softmax cross-entropy over each query's candidates on the validation split's queries, "
        f"LambdaRank's {o_deep['folds']} folds for the settings, {o_deep['epochs']} epochs, "
        f"{o_deep['parameters']:,} parameters. The validation split has few queries with the target "
        "among the candidates, which is why the item embeddings do not start from scratch. Test set "
        "(item rule, paired with LambdaRank):",
        "",
        *_office(off),
        "",
        f"By segment, NDCG@10 Deep − LambdaRank: {_ci(seg['same_day'], signed=True)} where the target "
        f"was reviewed on the same day as the last history item, {_ci(seg['later_day'], signed=True)} "
        "for later targets.",
        "",
        "## 8. In the store: release, A/B test and load",
        "",
        "The bundle carries both rankers; the model server runs each by its model type and returns "
        "LightGBM's score and the deep ranker's per target, and the api orders by the rank variant's "
        "ranker (an unknown name is refused). The runs use the simulator's shoppers (`sim/`), who click "
        "by the text similarity of an item to their test-period items.",
        "",
        f"- **Release** ([release_deep.md](release_deep.md)): validation, a "
        f"{rel['args']['canary_percent']} % canary for {rel['args']['canary_seconds'] // 60} min "
        f"(guardrails {'passed' if can['pass'] else 'failed'}; CTR canary − the rest "
        f"{_pci(can['ctr_diff'])}), full rollout; then a bad bundle (SASRec trained with BCE) "
        f"activated without a canary and rolled back after {rel['args']['bad_seconds'] // 60} min. "
        f"The first page on the new version came {sw['full']['first_page_s']:.3f} s after the full "
        f"rollout's switch, on the restored one {sw['rollback']['first_page_s']:.3f} s after the "
        f"rollback's; {failed} of {views:,} page views failed. The bad release's CTR against the full "
        f"rollout's: {_pci(bad)}"
        + (
            f", which {rel['args']['bad_seconds'] // 60} minutes of simulated traffic cannot tell from "
            "zero: the guardrails catch failures and latency sooner than a worse model."
            if bad[1] < 0 < bad[2]
            else "."
        ),
        f"- **A/B** ([ab_deep.md](ab_deep.md)): an A/A (LightGBM in both arms), then LightGBM against "
        f"the deep ranker, {ab['users']:,} users split by the rank layer's buckets. SRM p = "
        f"{aa['srm']['p']:.3f} and {ab['srm']['p']:.3f}; the A/A's CTR difference p = "
        f"{aa_ctr['p']:.3f}. Home-feed CTR deep − LightGBM {_pci([ctr['diff'], *ctr['ci_delta']])} "
        f"({ctr['rel']:+.1%}), p = {ctr['p']:.3f}. Sponsored CTR {sp['rel']:+.1%} (p = {sp['p']:.3f}) "
        f"and revenue per 1,000 impressions {rpm['rel']:+.1%} (p = {rpm['p']:.3f})"
        + (
            f"; but the A/A split the users the same way, and there the same arm was already "
            f"{aa_sp['rel']:+.1%} (p = {aa_sp['p']:.3f}) and {aa_rpm['rel']:+.1%} "
            f"(p = {aa_rpm['p']:.3f}): part of the difference is who is in each arm."
            if min(sp["p"], rpm["p"]) < 0.05
            else "."
        ),
        f"- **Load** ([latency_deep.md](latency_deep.md)): the same ladder on the bundle without and "
        f"with the deep ranker. {_load(lad)}",
        "",
        "## 9. Inference latency of the KuaiRand model",
        "",
        f"27K's network exported to ONNX (checked against PyTorch row by row) and run with onnxruntime "
        f"{lat['onnxruntime']} on the CPU ({lat['machine']['chip']}): 300 rows a call, what the store's "
        f"Rank scores per request, {r300[2]['p50_ms']:.2f} ms (P99 {r300[2]['p99_ms']:.2f}) on 2 "
        f"threads, {r300[1]['p50_ms']:.2f} ms (P99 {r300[1]['p99_ms']:.2f}) on 1; 1,000 rows "
        f"{r1000[2]['p50_ms']:.2f} ms on 2 threads. The model is not served: its videos are not the "
        "store's items, and 1K's video embeddings alone (~1.1 GB) are above the model server's 1 GB "
        "limit.",
        "",
        "## 10. What these results do not show",
        "",
        "- **Real users**: the store's runs use simulated shoppers, whose clicks follow text "
        "similarity, and the store's deep ranker learnt from reviews. An online difference says how "
        "the simulator responds.",
        "- **Training noise at 27K**: one seed. On 1K the spread across three seeds (in the ablation "
        "report) is as large as several of the differences above, so a small difference may not "
        "survive a re-run; the intervals cover the sampling of users only.",
        "- **LightGBM at full scale**: on 27K it saw a tenth of the train rows, the deep model all of "
        "them.",
        "- **This machine's capacity**: the ladders compare two bundles under the same conditions, "
        "with other containers and macOS background work on the machine.",
        "",
        "## 11. Reproduce",
        "",
        "```bash",
        "make kuairand KUAIRAND=1K && make kuairand-prepare && make kuairand-baselines && make kuairand-deep",
        "make kuairand KUAIRAND=27K && make kuairand-spark KUAIRAND=27K && make kuairand-samples KUAIRAND=27K",
        "make kuairand-pack KUAIRAND=27K && make kuairand-kaggle KUAIRAND=27K  # then the Kaggle run, STEPS_27K.md",  # fmt: skip
        "make kuairand-reference KUAIRAND=27K && make kuairand-scale KUAIRAND=27K && make kuairand-latency KUAIRAND=27K",  # fmt: skip
        "make train-deep && make eval && make bundle  # the store's version, offline.md",
        "make release-drill NEW=<bundle> BAD=<bundle> RELEASE_NAME=deep && make ab AB_TEST=deep",
        "make load-ladder LADDER_OUT=artifacts/latency/deep/old.json  # and new.json; make load-deep-report",  # fmt: skip
        "make deep-ranker-report",
        "```",
    ]
    return "\n".join(lines) + "\n"


def write_report(files: dict = FILES, report=REPORT) -> None:
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    report.write_text(render({k: json.loads(p.read_text()) for k, p in files.items()}))
    print(f"report    {report}")


if __name__ == "__main__":
    write_report()
