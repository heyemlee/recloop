# ml

Offline side of RecLoop: dataset download and preprocessing, catalog export, database ingest,
models (Pop, ItemCF, SASRec), model bundles and the offline evaluation harness. Run everything
from the repo root through the Makefile (`make data`, `make ingest`, `make train`, `make eval`,
`make bundle`, `make test`); see `CLAUDE.md`.

`ann/` is the vector-index benchmark (Flat / IVF / HNSW / IVF-PQ on synthetic 64-d catalogs of
up to 1M items, and incremental index updates): `make ann` writes `docs/results/ann.md`.

`deep_ranker/` (in progress) is the deep multi-task ranker on KuaiRand: `make kuairand` downloads,
verifies and checks the dataset; `synthetic` writes a small KuaiRand-shaped copy for tests;
`ddp_check.py` checks a two-GPU machine (versions, kernels, DDP with one and two processes).
