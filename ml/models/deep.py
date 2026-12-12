"""The store's deep ranker: single-task DCN-v2 + target attention over RRF's candidates (M8).

Design §24.2 / §24.4: M8's network (ml.deep_ranker.model) without MMoE, trained on Office
Products the way LambdaRank is (ml.models.ranker): the same 300 RRF candidates, the same 10
features (ml.ranking.features), the recall models fitted on the train rows and the ranker on the
validation split, the same evaluation. What it adds are the items themselves: the candidate's
embedding and DIN's attention over the history's embeddings, both initialised from SASRec's item
embeddings (the validation split's 2,536 training queries are too few to learn 3,459 item
vectors from scratch).

  numeric    the 10 features, NaN = missing: ranks as log(rank), each column standardised with
             the training rows' mean and deviation, a missing value set to 0, and a 0 / 1
             missing flag per column
  items      the candidate's embedding (index item_id + 1; 0 = padding, a zero vector)
  attention  DIN's activation unit: the candidate's embedding is the query, the history's items
             the keys
  cross      DCN-v2's full-rank cross layers over [numeric, flags, candidate, attention]
  bottom     an MLP and a tower: one logit per candidate (the next reviewed item)

Loss: the softmax cross-entropy of a query's candidates (its target is the one positive); queries
without the target among the candidates are left out of training, as for LambdaRank. Items
outside the candidates score -inf, as for RRF.

Trained by `make train-deep` (ml.models.train_deep), loaded by `make eval` and the bundle, which
exports `Serve` (one request: the model server's inputs) to ONNX.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.deep_ranker import model as dr
from ml.eval.splits import HISTORY_LEN, Split
from ml.models.rrf import RRF, dense
from ml.ranking import candidates as cand_mod
from ml.ranking import features as feat

LOG_COLUMNS = ("sasrec_rank", "itemcf_rank", "pop_rank")  # ranks enter as log(max(rank, 1))
TARGETS = ("next",)  # one task: the next reviewed item
SCORE_CHUNK = 64  # queries per forward pass when scoring
ONNX_INPUTS = ("features", "items", "history")


@dataclass(frozen=True)
class DeepParams:
    freeze: bool = False  # keep SASRec's item embeddings as they are
    lr: float = 1e-3
    batch: int = 32  # queries per step
    max_epochs: int = 30
    patience: int = 4  # epochs without a better held-out NDCG@10
    seed: int = 20261212

    def label(self) -> str:
        emb = "frozen" if self.freeze else "fine-tuned"
        return f"SASRec's item embeddings {emb}, Adam lr {self.lr:g}, {self.batch} queries a step"


def log_ranks(x: np.ndarray) -> np.ndarray:
    """The features as the network reads them before standardising (float64)."""
    v = np.asarray(x, dtype=np.float64).copy()
    cols = [feat.FEATURES.index(f) for f in LOG_COLUMNS]
    v[..., cols] = np.log(np.maximum(v[..., cols], 1.0))  # a rank below 1 reads as 1
    return v


def standardisation(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each column's mean and deviation over the training rows' present values."""
    v = log_ranks(rows)
    present = ~np.isnan(v)
    count = present.sum(axis=0)
    mean = np.where(present, v, 0.0).sum(axis=0) / np.maximum(count, 1)
    var = np.where(present, (v - mean) ** 2, 0.0).sum(axis=0) / np.maximum(count, 1)
    std = np.sqrt(var)
    return mean.astype(np.float32), np.where(std > 1e-6, std, 1.0).astype(np.float32)


class Net(nn.Module):
    def __init__(self, vectors: np.ndarray, mean: np.ndarray, std: np.ndarray, freeze=False):
        super().__init__()
        n, d = vectors.shape
        table = torch.zeros(n + 1, d)
        table[1:] = torch.as_tensor(np.asarray(vectors), dtype=torch.float32)
        self.item = nn.Embedding.from_pretrained(table, freeze=freeze, padding_idx=0)
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))
        self.register_buffer("log_cols", torch.tensor([f in LOG_COLUMNS for f in feat.FEATURES]))
        self.unit = nn.Sequential(
            dr.mlp((4 * d, dr.ATTENTION_HIDDEN)), nn.Linear(dr.ATTENTION_HIDDEN, 1)
        )
        width = 2 * len(feat.FEATURES) + 2 * d
        self.cross = nn.ModuleList(nn.Linear(width, width) for _ in range(dr.CROSS_LAYERS))
        self.bottom = dr.mlp((width, *dr.HIDDEN))
        self.tower = nn.Sequential(
            dr.mlp((dr.HIDDEN[-1], dr.TOWER)), nn.Linear(dr.TOWER, len(TARGETS))
        )

    def numeric(self, x: torch.Tensor) -> torch.Tensor:
        miss = torch.isnan(x)
        v = torch.where(self.log_cols, torch.log(torch.clamp(x, min=1.0)), x)  # as log_ranks
        v = (v - self.mean) / self.std
        return torch.cat([torch.where(miss, torch.zeros_like(v), v), miss.to(v.dtype)], -1)

    def forward(self, x: torch.Tensor, items: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """x (Q, C, F) the candidates' features, items (Q, C) their ids (-1 pads), history (Q, L)
        item ids, most recent last (-1 pads) -> (Q, C, targets) logits."""
        q = self.item(items + 1)  # (Q, C, D)
        k = self.item(history + 1)  # (Q, L, D)
        nq, nc, d = q.shape
        nl = k.shape[1]
        keys = k[:, None].expand(nq, nc, nl, d).reshape(nq * nc, nl, d)
        keep = (history >= 0)[:, None].expand(nq, nc, nl).reshape(nq * nc, nl)
        att = dr.din(self.unit, q.reshape(nq * nc, d), keys, keep).reshape(nq, nc, d)
        x0 = torch.cat([self.numeric(x), q, att], -1)
        h = x0
        for layer in self.cross:
            h = x0 * layer(h) + h
        return self.tower(self.bottom(h))


@torch.no_grad()
def predict(net: Net, x: np.ndarray, items: np.ndarray, history: np.ndarray) -> np.ndarray:
    """(Q, C) float32 logits of the first target; padded slots are scored too (callers mask)."""
    net.eval()
    out = np.empty(items.shape, dtype=np.float32)
    for s in range(0, len(items), SCORE_CHUNK):
        e = s + SCORE_CHUNK
        out[s:e] = net(
            torch.from_numpy(np.ascontiguousarray(x[s:e], dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(items[s:e], dtype=np.int64)),
            torch.from_numpy(np.ascontiguousarray(history[s:e], dtype=np.int64)),
        )[..., 0].numpy()
    return out


class Serve(nn.Module):
    """One request as the model server runs it: features (n, F) float32 (NaN = missing), items
    (n,) int64, history (HISTORY_LEN,) int64 item ids, most recent last, left-padded with -1 ->
    scores (n, targets) float32."""

    def __init__(self, net: Net):
        super().__init__()
        self.net = net

    def forward(self, features, items, history):
        return self.net(features[None], items[None], history[None])[0]


def export_onnx(net: Net, path: Path) -> None:
    n = torch.export.Dim("n", min=1)
    example = (
        torch.zeros(5, len(feat.FEATURES)),
        torch.arange(5, dtype=torch.int64),
        torch.full((HISTORY_LEN,), -1, dtype=torch.int64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(
            Serve(net.eval()),
            example,
            str(path),
            input_names=list(ONNX_INPUTS),
            output_names=["scores"],
            dynamic_shapes=({0: n}, {0: n}, None),
            opset_version=18,
            dynamo=True,
            external_data=False,
            verbose=False,
        )


class Deep:
    name = "Deep"

    def __init__(
        self, rrf: RRF, tables: feat.ItemTables, net: Net, params: DeepParams, epochs: int
    ):
        self.rrf, self.tables, self.net, self.params, self.epochs = rrf, tables, net, params, epochs

    def fit(self, sequences, num_items: int) -> Deep:
        return self  # trained by train_deep on the validation split; see module docstring

    def candidate_scores(self, split: Split) -> np.ndarray:
        """(n, depth) logits of RRF's candidates (padded slots NaN)."""
        c = self.rrf.candidates(split)
        x = feat.compute(c, split.history, self.tables)
        s = predict(self.net, x, c.items, split.history_matrix())
        return np.where(c.valid(), s, np.nan)

    def score(self, split: Split) -> np.ndarray:
        return dense(self.rrf.candidates(split).items, self.candidate_scores(split))

    def describe(self) -> str:
        return (
            f"DCN-v2 ({dr.CROSS_LAYERS} cross layers) + target attention over the history, one "
            f"task, re-ranking RRF's {cand_mod.CANDIDATE_DEPTH} candidates from the "
            f"{len(feat.FEATURES)} features and the items' embeddings; {self.params.label()}, "
            f"{self.epochs} epochs; trained on the validation split"
        )

    def save(self, directory: Path, tuning: dict) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "params": asdict(self.params),
                "epochs": self.epochs,
                "shape": list(self.net.item.weight.shape),
                "state_dict": self.net.state_dict(),
            },
            directory / "model.pt",
        )
        (directory / "tuning.json").write_text(json.dumps(tuning, indent=2) + "\n")

    @classmethod
    def load(cls, directory: Path, rrf: RRF, tables: feat.ItemTables) -> tuple[Deep, dict]:
        tuning = json.loads((directory / "tuning.json").read_text())
        if tuple(tuning["features"]) != feat.FEATURES:
            raise SystemExit(f"{directory}: trained on other features; run `make train-deep`")
        ckpt = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
        n, d = ckpt["shape"]
        params = DeepParams(**ckpt["params"])
        f = len(feat.FEATURES)
        net = Net(np.zeros((n - 1, d)), np.zeros(f), np.ones(f), params.freeze)
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return cls(rrf, tables, net, params, ckpt["epochs"]), tuning
