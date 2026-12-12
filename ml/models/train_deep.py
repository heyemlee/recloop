"""Train and tune the deep ranker on the validation split: `make train-deep` (M8, design §24.4).

The protocol is `make train-ranker`'s (ml.models.train_ranker), so the two compare directly:

  1. the recall models fitted on the train rows (train_ranker.recall_models), RRF's 300
     candidates per validation sample and their 10 features (ml.ranking.features);
  2. 4-fold cross-validation over the validation users (train_ranker.fold_of_users, the same
     folds): each configuration trains on three folds' queries that have the target among the
     candidates and is checked after every epoch by the held-out NDCG@10 of every sample of the
     fourth (item rule, all items ranked, a target outside the candidates is a miss); it stops
     after `patience` epochs without a better one;
  3. the configuration with the best mean held-out NDCG@10 is refitted on all training queries
     for the mean of its folds' best epochs.

CPU, fixed seeds and thread count: training again with the same --threads gives the same
weights. The test split is never touched here. Writes artifacts/models/deep/{model.pt,
tuning.json}.

Usage: python -m ml.models.train_deep [--threads 4]
"""

from __future__ import annotations

import argparse
import itertools
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ml import paths
from ml.eval import metrics
from ml.eval.splits import NUM_ITEMS, load_split, train_sequences
from ml.models import deep, train_ranker, train_sasrec
from ml.models.pop import Pop
from ml.models.rrf import RRF, dense
from ml.ranking import candidates as cand_mod
from ml.ranking import features as feat

OUT = paths.ARTIFACTS / "models" / "deep"
GRID = {"freeze": (False, True), "lr": (1e-3, 3e-4)}
SELECT_BY = "NDCG@10"


@dataclass
class Run:
    net: deep.Net
    curve: list[dict] = field(default_factory=list)
    best_epoch: int = 0
    best: dict | None = None


def held_out(s: np.ndarray, items: np.ndarray, target: np.ndarray, tie_pos: np.ndarray) -> dict:
    """Item-rule HR@10 / NDCG@10 of every sample (a target outside the candidates is a miss)."""
    scores = dense(items, np.where(items >= 0, s, np.nan))
    r = metrics.ranks_of(scores, target, tie_pos)
    return metrics.summarize(metrics.per_sample(r, (10,)))


def target_slots(items: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Each sample's target position among its candidates, -1 if it is not one."""
    hit = (items == target[:, None]) & (items >= 0)
    return np.where(hit.any(axis=1), hit.argmax(axis=1), -1)


def fit(
    params: deep.DeepParams,
    vectors: np.ndarray,
    data: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    train_idx: np.ndarray,
    held: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    epochs: int | None = None,
) -> Run:
    """Train on the queries `train_idx` of data = (x, items, history, target slot). With `held`
    (sample indices, targets, tie_pos) every epoch is checked and training stops on patience;
    without it, it runs `epochs` epochs."""
    x, items, history, slot = data
    torch.manual_seed(params.seed)
    rng = np.random.default_rng(params.seed)
    mean, std = deep.standardisation(x[train_idx][items[train_idx] >= 0])
    run = Run(deep.Net(vectors, mean, std, params.freeze))
    opt = torch.optim.Adam([p for p in run.net.parameters() if p.requires_grad], lr=params.lr)
    xt, it, ht = (torch.from_numpy(a) for a in (x, items, history))
    st = torch.from_numpy(slot)
    waited = 0
    for epoch in range(1, (epochs or params.max_epochs) + 1):
        run.net.train()
        order = rng.permutation(train_idx)
        total = 0.0
        for s in range(0, len(order), params.batch):
            b = torch.from_numpy(order[s : s + params.batch])
            logits = run.net(xt[b], it[b], ht[b])[..., 0].masked_fill(it[b] < 0, float("-inf"))
            loss = nn.functional.cross_entropy(logits, st[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(b)
        point = {"epoch": epoch, "train_loss": round(total / len(order), 6)}
        if held is not None:
            idx, target, tie_pos = held
            m = held_out(
                deep.predict(run.net, x[idx], items[idx], history[idx]), items[idx], target, tie_pos
            )
            point |= m
            if run.best is None or m[SELECT_BY] > run.best[SELECT_BY]:
                run.best, run.best_epoch, waited = m, epoch, 0
            else:
                waited += 1
        run.curve.append(point)
        if held is not None and waited >= params.patience:
            break
    if held is None:
        run.best_epoch = len(run.curve)
    return run


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--threads", type=int, default=4, help="torch threads")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    t0 = time.monotonic()
    if not train_sasrec.CHECKPOINT.exists():
        raise SystemExit("no SASRec checkpoint: run `make train` first")
    from ml.eval.run import Evaluator

    train, valid = load_split("train"), load_split("valid")
    pop_counts = Pop().fit(train_sequences(train), NUM_ITEMS).counts
    ev = Evaluator(np.lexsort((np.arange(NUM_ITEMS), -pop_counts)))
    sources, recall_info = train_ranker.recall_models(valid, ev)
    rrf = RRF(sources, cand_mod.CONTROL_WEIGHTS)
    tables = feat.ItemTables.build(pop_counts)
    c = rrf.candidates(valid)
    data = (
        feat.compute(c, valid.history, tables),
        c.items.astype(np.int64),
        valid.history_matrix(),
        target_slots(c.items, valid.target),
    )
    has_pos = data[3] >= 0
    fold = train_ranker.fold_of_users(valid.user)
    vectors = sources["sasrec"].item_vectors()
    print(
        f"valid    {len(valid):,} samples, {has_pos.sum():,} with the target among the "
        f"candidates; features in {time.monotonic() - t0:.0f}s"
    )

    keys = list(GRID)
    trials = []
    for combo in itertools.product(*GRID.values()):
        params = deep.DeepParams(**dict(zip(keys, combo, strict=True)))
        folds_out = []
        for k in range(train_ranker.FOLDS):
            t = time.monotonic()
            idx = np.flatnonzero(fold == k)
            run = fit(
                params,
                vectors,
                data,
                np.flatnonzero((fold != k) & has_pos),
                held=(idx, valid.target[idx], ev.tie_pos),
            )
            folds_out.append(
                {
                    "fold": k,
                    "best_epoch": run.best_epoch,
                    "held_out": run.best,
                    "curve": run.curve,
                    "seconds": round(time.monotonic() - t, 1),
                }
            )
            print(
                f"  {params.label():70s} fold {k}: best epoch {run.best_epoch:2d} of "
                f"{len(run.curve):2d}, held-out NDCG@10 {run.best['NDCG@10']:.4f}  "
                f"({folds_out[-1]['seconds']:.0f}s)"
            )
        mean = {m: float(np.mean([f["held_out"][m] for f in folds_out])) for m in run.best}
        trials.append({"params": params.__dict__, "folds": folds_out, "cv": mean})
    best = max(trials, key=lambda t: (t["cv"][SELECT_BY], t["cv"]["HR@10"]))
    params = deep.DeepParams(**best["params"])
    epochs = max(1, int(round(np.mean([f["best_epoch"] for f in best["folds"]]))))

    t = time.monotonic()
    run = fit(params, vectors, data, np.flatnonzero(has_pos), epochs=epochs)
    tuning = {
        "features": list(feat.FEATURES),
        "targets": list(deep.TARGETS),
        "params": params.__dict__,
        "epochs": epochs,
        "grid": {k: list(v) for k, v in GRID.items()},
        "folds": train_ranker.FOLDS,
        "fold_seed": train_ranker.FOLD_SEED,
        "select_by": SELECT_BY,
        "trials": trials,
        "selected": trials.index(best),
        "train": {
            "samples": len(valid),
            "queries": int(has_pos.sum()),
            "rows": int((data[1][has_pos] >= 0).sum()),
            "curve": run.curve,
            "seconds": round(time.monotonic() - t, 1),
        },
        "parameters": sum(p.numel() for p in run.net.parameters() if p.requires_grad),
        "recall": recall_info
        | {
            "sasrec_sha256": train_ranker._sha256(train_sasrec.CHECKPOINT),
            "weights": cand_mod.CONTROL_WEIGHTS,
        },
        "torch": torch.__version__,
        "threads": args.threads,
        "seconds": round(time.monotonic() - t0, 1),
    }
    deep.Deep(rrf, tables, run.net, params, epochs).save(OUT, tuning)
    print(
        f"deep     {params.label()}, {epochs} epochs, CV NDCG@10 {best['cv']['NDCG@10']:.4f} "
        f"(HR@10 {best['cv']['HR@10']:.4f}); {tuning['seconds']:.0f}s -> {OUT.relative_to(paths.ROOT)}"
    )


if __name__ == "__main__":
    main()
