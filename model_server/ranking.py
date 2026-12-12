"""The ranking part of a bundle (M4): features, the LightGBM ranker (ONNX) and the pCTR model.

The bundle's features.json holds the item tables; this module computes the same features as
ml/ranking/features.py (one row per candidate, float32, NaN = missing):

    sasrec_score, sasrec_rank, itemcf_score, itemcf_rank, pop_rank   from the recall sources' hits
    pop_log, n_sources, price_bucket, cat2_overlap, leaf_overlap      from the tables + history

ranker.onnx scores organic candidates (LightGBM); deep_ranker.onnx (M8, when the bundle has one)
scores them again, a logit per target, from the same features, the items and the history.
Each ranker entry of the manifest records its model type, and this module loads it by that type
(RUNNERS); a type it does not run refuses the bundle. pctr.json is a logistic regression over a fixed design of
those features plus the slot and the position (ml/models/pctr.py) and, when it has the CTR
columns, the item's recent impressions and clicks (the api's item CTR table, sent with each ad
candidate): a smoothed CTR in log-odds and log(1 + impressions), for the last hour and day. Both
are checked at load: rank_golden.json and deep_golden.json replay validation queries (features
from the hits, then scores) and pctr.json carries golden rows; a bundle that disagrees is refused.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FEATURES = (
    "sasrec_score",
    "sasrec_rank",
    "itemcf_score",
    "itemcf_rank",
    "pop_rank",
    "pop_log",
    "n_sources",
    "price_bucket",
    "cat2_overlap",
    "leaf_overlap",
)
SOURCES = ("sasrec", "itemcf", "pop")  # the home feed's sources; n_sources counts these
# The pCTR's CTR columns (ml.models.pctr.CTR_COLUMNS) from the counts [impressions, clicks] of
# the hour, then of the day; missing counts are 0, which is the prior.
CTR_COLUMNS = ("ictr_1h_logit", "ictr_1h_imp_log", "ictr_24h_logit", "ictr_24h_imp_log")
CTR_RATE_CLIP = 1e-6


def ctr_columns(counts: np.ndarray, prior: float, strength: float) -> dict[str, np.ndarray]:
    """ml.models.pctr.ctr_columns: (clicks + strength x prior) / (impressions + strength) in
    log-odds (clipped away from 0 and 1), and log(1 + impressions), per window."""
    c = np.nan_to_num(np.asarray(counts, dtype=np.float64).reshape(-1, 4), nan=0.0)
    out = {}
    for name, i in (("1h", 0), ("24h", 2)):
        imp, clk = c[:, i], c[:, i + 1]
        rate = np.clip(
            (clk + strength * prior) / (imp + strength), CTR_RATE_CLIP, 1 - CTR_RATE_CLIP
        )
        out[f"ictr_{name}_logit"] = np.log(rate) - np.log1p(-rate)
        out[f"ictr_{name}_imp_log"] = np.log1p(imp)
    return out


ZERO_THRESHOLD = 1e-35  # LightGBM reads |x| <= 1e-35 as 0 (ml/ranking/onnx_trees.py)


class RankingError(Exception):
    """The ranking files are missing, inconsistent or disagree with their golden data."""


@dataclass(frozen=True)
class PCTRModel:
    columns: tuple[str, ...]
    continuous: frozenset[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    reference_position: int
    name: str
    ctr_prior: float | None = None  # the CTR columns' prior and its strength (impressions)
    ctr_strength: float | None = None

    @classmethod
    def from_json(cls, m: dict) -> PCTRModel:
        if tuple(m["features"]) != FEATURES:
            raise RankingError(
                f"pctr.json is over {m['features']}, this server computes {FEATURES}"
            )
        ctr = m.get("ctr")
        if any(c in CTR_COLUMNS for c in m["columns"]) and ctr is None:
            raise RankingError("pctr.json has CTR columns but no CTR prior")
        return cls(
            tuple(m["columns"]),
            frozenset(m["continuous"]),
            np.asarray(m["mean"], dtype=np.float64),
            np.asarray(m["scale"], dtype=np.float64),
            np.asarray(m["coef"], dtype=np.float64),
            float(m["intercept"]),
            int(m["reference_position"]),
            str(m["model"]),
            None if ctr is None else float(ctr["prior"]),
            None if ctr is None else float(ctr["strength"]),
        )

    @property
    def uses_ctr(self) -> bool:
        return self.ctr_prior is not None

    def design(
        self, x: np.ndarray, pos: np.ndarray, sponsored: np.ndarray, counts=None
    ) -> np.ndarray:
        """The model's columns from feature rows (ml.models.pctr.design, by column name); counts
        (n, 4) are the items' [impressions, clicks] of the hour and the day, NaN or None when
        missing."""
        x = np.asarray(x, dtype=np.float64)
        col = {f: x[:, i] for i, f in enumerate(FEATURES)}
        if self.uses_ctr:
            c = np.full((len(x), 4), np.nan) if counts is None else counts
            col.update(ctr_columns(c, self.ctr_prior, self.ctr_strength))
        pos = np.asarray(pos, dtype=np.int64)
        bucket = np.where(pos <= 10, pos - 1, np.where(pos <= 20, 10, 11))
        price = col["price_bucket"]
        out = np.zeros((len(x), len(self.columns)))
        for j, name in enumerate(self.columns):
            if name in self.continuous:
                out[:, j] = np.nan_to_num(col[name], nan=0.0)
            elif name == "sasrec_missing":
                out[:, j] = np.isnan(col["sasrec_score"])
            elif name == "price_unknown":
                out[:, j] = np.isnan(price)
            elif name.startswith("price_"):
                out[:, j] = price == int(name.removeprefix("price_"))
            elif name == "sponsored":
                out[:, j] = np.asarray(sponsored, dtype=np.float64)
            elif name == "pos_11_20":
                out[:, j] = bucket == 10
            elif name == "pos_21_up":
                out[:, j] = bucket == 11
            elif name.startswith("pos_"):
                out[:, j] = bucket == int(name.removeprefix("pos_")) - 1
            else:
                raise RankingError(f"pctr.json: unknown column {name!r}")
        return out

    def predict(self, x: np.ndarray, pos=None, sponsored=None, counts=None) -> np.ndarray:
        n = len(x)
        pos = np.full(n, self.reference_position) if pos is None else pos
        sponsored = np.ones(n) if sponsored is None else sponsored
        z = (self.design(x, pos, sponsored, counts) - self.mean) / self.scale
        return 1.0 / (1.0 + np.exp(-(z @ self.coef + self.intercept)))


@dataclass(frozen=True)
class DeepRanker:
    """M8's deep ranker (ml.models.deep.Serve as ONNX): a logit per target for each candidate,
    from its feature row, its item id and the history."""

    session: object  # onnxruntime session
    targets: tuple[str, ...]
    history_len: int
    num_items: int
    name: str = "deep"

    def scores(self, history: list[int], items: np.ndarray, x: np.ndarray) -> np.ndarray:
        """(n, targets) float32; history is oldest first (items outside the catalog dropped)."""
        known = [i for i in history if 0 <= i < self.num_items][-self.history_len :]
        h = np.full(self.history_len, -1, dtype=np.int64)
        if known:
            h[self.history_len - len(known) :] = known
        feed = {
            "features": np.ascontiguousarray(x, dtype=np.float32),
            "items": np.asarray(items, dtype=np.int64),
            "history": h,
        }
        return self.session.run(None, feed)[0]


class Ranking:
    def __init__(
        self,
        tables: dict,
        ranker=None,
        pctr: PCTRModel | None = None,
        deep: DeepRanker | None = None,
    ):
        if tuple(tables["features"]) != FEATURES:
            raise RankingError(
                f"features.json lists {tables['features']}, this server computes {FEATURES}"
            )
        self.pop_log = np.log1p(np.asarray(tables["pop_count"], dtype=np.float64))
        self.price_bucket = np.asarray(
            [math.nan if v is None else float(v) for v in tables["price_bucket"]]
        )
        self.cat2 = np.asarray(tables["cat2"], dtype=np.int64)
        self.leaf = np.asarray(tables["leaf"], dtype=np.int64)
        self.num_items = len(self.cat2)
        self.ranker = ranker  # onnxruntime session (or None)
        self.pctr = pctr
        self.deep = deep

    def _overlaps(self, history: list[int], items: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = np.asarray([i for i in history if 0 <= i < self.num_items], dtype=np.int64)
        out = []
        for table in (self.cat2, self.leaf):
            codes = table[h] if len(h) else np.empty(0, dtype=np.int64)
            codes = codes[codes >= 0]
            cand = table[items]
            same = (cand[:, None] == codes[None, :]).sum(axis=1).astype(np.float64)
            share = same / len(h) if len(h) else np.full(len(items), np.nan)
            out.append(np.where(cand < 0, np.nan, share))
        return out[0], out[1]

    def features(
        self, history: list[int], items: list[int], hits: list[list[tuple[str, int, float]]]
    ) -> np.ndarray:
        """(n, F) float32 for organic candidates with their sources' (source, rank, score)."""
        ids = np.asarray(items, dtype=np.int64)
        n = len(ids)
        if n and (ids.min() < 0 or ids.max() >= self.num_items):
            raise ValueError("candidate item outside the catalog")
        x = np.full((n, len(FEATURES)), np.nan)
        col = {f: i for i, f in enumerate(FEATURES)}
        n_src = np.zeros(n)
        for j, item_hits in enumerate(hits):
            for source, rank, score in item_hits:
                if source in SOURCES:
                    n_src[j] += 1
                    if source != "pop":
                        x[j, col[f"{source}_score"]] = score
                    x[j, col[f"{source}_rank"]] = rank
        self._fill_item_columns(x, col, history, ids, n_src)
        return x.astype(np.float32)

    def ad_features(
        self, history: list[int], items: list[int], relevance: np.ndarray
    ) -> np.ndarray:
        """(n, F) float32 for ad candidates: no recall hits, SASRec relevance as sasrec_score."""
        ids = np.asarray(items, dtype=np.int64)
        x = np.full((len(ids), len(FEATURES)), np.nan)
        col = {f: i for i, f in enumerate(FEATURES)}
        x[:, col["sasrec_score"]] = np.asarray(relevance, dtype=np.float32)
        self._fill_item_columns(x, col, history, ids, np.zeros(len(ids)))
        return x.astype(np.float32)

    def _fill_item_columns(self, x, col, history, ids, n_src) -> None:
        x[:, col["pop_log"]] = self.pop_log[ids]
        x[:, col["n_sources"]] = n_src
        x[:, col["price_bucket"]] = self.price_bucket[ids]
        cat2, leaf = self._overlaps(history, ids)
        x[:, col["cat2_overlap"]] = cat2
        x[:, col["leaf_overlap"]] = leaf

    def scores(self, x: np.ndarray) -> np.ndarray:
        if self.ranker is None or len(x) == 0:
            return np.empty(0, dtype=np.float32)
        inputs = np.where(np.abs(x) <= ZERO_THRESHOLD, np.float32(0), x).astype(np.float32)
        return self.ranker.run(None, {"features": np.ascontiguousarray(inputs)})[0][:, 0]

    def deep_scores(self, history: list[int], items: list[int], x: np.ndarray) -> np.ndarray:
        """(n, targets) logits of the deep ranker; (0, targets) for no candidates."""
        if self.deep is None:
            return np.empty((len(x), 0), dtype=np.float32)
        if len(x) == 0:
            return np.empty((0, len(self.deep.targets)), dtype=np.float32)
        return self.deep.scores(history, np.asarray(items, dtype=np.int64), x)


def _onnx_ranker(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


RANKER_ENTRIES = ("ranker", "deep")  # the manifest's ranker entries (M4, M8)
RUNNERS = ("lightgbm", "deep")  # the model types this server runs


def load(path: Path, manifest: dict, check_golden: bool = True) -> Ranking | None:
    """The bundle's ranking part, or None for a bundle from before M4 (no features.json). Each
    ranker entry is loaded by the model type it records: LightGBM scores Rank's `scores`, the
    deep ranker its `deep_scores`; one ranker per type."""
    spec = manifest.get("ranking")
    if spec is None:
        return None
    tables = json.loads((path / spec["file"]).read_text())
    entries = {}
    for key in RANKER_ENTRIES:
        if key not in spec:
            continue
        model = spec[key].get("model")
        if model not in RUNNERS:
            raise RankingError(f"ranking.{key}: this server does not run {model!r} models")
        if model in entries:
            raise RankingError(f"ranking.{key}: a second {model} ranker")
        entries[model] = spec[key]
    ranker = deep = None
    if "lightgbm" in entries:
        ranker = _onnx_ranker(path / entries["lightgbm"]["file"])
    if "deep" in entries:
        deep = DeepRanker(
            _onnx_ranker(path / entries["deep"]["file"]),
            tuple(entries["deep"]["targets"]),
            int(manifest["history_len"]),
            int(manifest["num_items"]),
        )
    pctr = None
    if "pctr" in manifest:
        pctr_doc = json.loads((path / manifest["pctr"]["file"]).read_text())
        pctr = PCTRModel.from_json(pctr_doc)
    r = Ranking(tables, ranker, pctr, deep)
    if r.num_items != int(manifest["num_items"]):
        raise RankingError(
            f"features.json has {r.num_items} items, the manifest {manifest['num_items']}"
        )
    if check_golden:
        if ranker is not None:
            golden_ranker(r, json.loads((path / entries["lightgbm"]["golden_file"]).read_text()))
        if deep is not None:
            golden_deep(r, json.loads((path / entries["deep"]["golden_file"]).read_text()))
        if pctr is not None:
            golden_pctr(pctr, pctr_doc["golden"])
    return r


def _nan(values) -> np.ndarray:
    return np.asarray([math.nan if v is None else v for v in values], dtype=np.float64)


def golden_ranker(r: Ranking, golden: dict) -> dict:
    worst_f, worst_s = 0.0, 0.0
    for q in golden["queries"]:
        hits = [[(s, int(k), float(v)) for s, k, v in h] for h in q["hits"]]
        x = r.features(q["history"], q["items"], hits)
        want = np.asarray([_nan(row) for row in q["features"]])
        if not np.array_equal(np.isnan(x), np.isnan(want)):
            raise RankingError(
                f"rank_golden.json: missing features differ (valid row {q['valid_row']})"
            )
        diff = np.nan_to_num(np.abs(x - want), nan=0.0)
        worst_f = max(worst_f, float(diff.max(initial=0.0)))
        worst_s = max(
            worst_s, float(np.abs(r.scores(x) - np.asarray(q["scores"])).max(initial=0.0))
        )
    out = {
        "queries": len(golden["queries"]),
        "max_feature_diff": worst_f,
        "max_score_diff": worst_s,
    }
    if worst_f > golden["feature_tolerance"] or worst_s > golden["score_tolerance"]:
        raise RankingError(f"rank_golden.json disagrees: {out}")
    return out


def golden_deep(r: Ranking, golden: dict) -> dict:
    """deep_golden.json: features from the hits as for the LightGBM ranker, then the deep
    ranker's scores of every target."""
    if tuple(golden["targets"]) != r.deep.targets:
        raise RankingError(f"deep_golden.json: targets {golden['targets']}, model {r.deep.targets}")
    worst_f, worst_s = 0.0, 0.0
    for q in golden["queries"]:
        hits = [[(s, int(k), float(v)) for s, k, v in h] for h in q["hits"]]
        x = r.features(q["history"], q["items"], hits)
        want = np.asarray([_nan(row) for row in q["features"]])
        if not np.array_equal(np.isnan(x), np.isnan(want)):
            raise RankingError(
                f"deep_golden.json: missing features differ (valid row {q['valid_row']})"
            )
        worst_f = max(worst_f, float(np.nan_to_num(np.abs(x - want), nan=0.0).max(initial=0.0)))
        got = r.deep_scores(q["history"], q["items"], x)
        worst_s = max(worst_s, float(np.abs(got - np.asarray(q["scores"])).max(initial=0.0)))
    out = {
        "queries": len(golden["queries"]),
        "max_feature_diff": worst_f,
        "max_score_diff": worst_s,
    }
    if worst_f > golden["feature_tolerance"] or worst_s > golden["score_tolerance"]:
        raise RankingError(f"deep_golden.json disagrees: {out}")
    return out


def golden_pctr(m: PCTRModel, golden: dict) -> dict:
    rows = golden["rows"]
    x = np.asarray([_nan(g["features"]) for g in rows])
    counts = np.asarray([_nan(g.get("counts") or [None] * 4) for g in rows])
    got = m.predict(
        x,
        np.asarray([g["pos"] for g in rows]),
        np.asarray([g["sponsored"] for g in rows]),
        counts,
    )
    worst = float(np.abs(got - np.asarray([g["pctr"] for g in rows])).max(initial=0.0))
    if worst > golden["tolerance"]:
        raise RankingError(f"pctr.json golden rows disagree: max |diff| {worst:.2e}")
    return {"rows": len(rows), "max_diff": worst}
