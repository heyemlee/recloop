"""Deep multi-task ranker (M8, docs/design.md §24; in progress): PyTorch DCN-v2 + target
attention + MMoE that predicts click, long view and like for each candidate, every score
calibrated.

Its multi-task data is KuaiRand (`kuairand`): every log row is an exposure with its labels, and
a log of randomly exposed videos gives an evaluation set free of the recommender's exposure
bias. Office Products, the store's catalog, has reviews only (no exposures, watch time or
likes), so those labels exist only in KuaiRand. The KuaiRand model stays offline (its videos
are not the store's items; it gets an ONNX latency test only). The store's ranking stage gets a
single-task version trained on Office Products (no MMoE, item embeddings initialised from
SASRec's), compared with LambdaRank on the same candidates and protocol.

  kuairand    the dataset: Zenodo archives (size, MD5), files, columns, labels, statistics
  download    fetch, verify, unpack and check a version: `make kuairand` (KUAIRAND=1K|27K|Pure)
  synthetic   a small KuaiRand-shaped dataset for tests and local runs
  prepare     CSV -> Parquet by day, with the checks: `make kuairand-prepare` (1K, Pure)
  split       the time split (history / train / valid / test, random exposures apart)
  ddp_check   a two-GPU machine's versions and kernels, and DDP with one and two processes
              (standalone: it runs with the training machine's own torch)

Data: data/raw/kuairand/ (RECLOOP_KUAIRAND_DIR moves it) holds the archives, the unpacked
KuaiRand-<version>/ directories and what `download` found in them (KuaiRand-<version>.json);
data/processed/kuairand/KuaiRand-<version>/ the Parquet, prepare.json and split.json.
"""
