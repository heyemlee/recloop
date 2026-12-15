<div align="center">

# RecLoop

**A recommendation and ad serving system that runs on one laptop.**

RecLoop combines a Go API and Python ranking models to personalize an office supply store. It auctions sponsored slots, bills each eligible click once and checks the shopping assistant’s suggestions against the catalog. Shopper events flow back into training, and new models roll out after validation and a canary.

[![Go](https://img.shields.io/badge/Go-1.27-00ADD8?style=flat-square&logo=go&logoColor=white)](serving/go.mod)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](ml/pyproject.toml)
[![Next.js](https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs&logoColor=white)](web/package.json)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18_%2B_pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](deploy/docker-compose.yml)
[![Redis](https://img.shields.io/badge/Redis-8-FF4438?style=flat-square&logo=redis&logoColor=white)](deploy/docker-compose.yml)
[![Redpanda](https://img.shields.io/badge/Redpanda-Kafka_API-E2401B?style=flat-square)](deploy/docker-compose.yml)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-kind_%2B_Helm-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](deploy/helm)
[![CI](https://github.com/heyemlee/recloop/actions/workflows/ci.yml/badge.svg)](https://github.com/heyemlee/recloop/actions/workflows/ci.yml)

[Architecture](#architecture) · [Key results](#key-results) · [Core design](#core-design) · [Tech stack](#tech-stack) · [Quick start](#quick-start) · [Docs](#docs) · [中文](README.zh-CN.md)

</div>

<p align="center">
  <img src="docs/demo.webp" width="960" alt="Switching shoppers changes the home feed. Show Insights reveals retrieval times, LightGBM ranking, shopper history and experiment assignments. The demo traces a product’s score, finds similar items with pgvector, checks ink compatibility and budget, then compares actual and predicted click-through rates in a sample ad report." />
  <br>
  <sub>20s at 1.5× · Show Insights reveals how products are ranked and filtered. A sample ad report compares actual and predicted CTR.</sub>
</p>

## Architecture

Every click updates the shopper’s history for the **next recommendation** and can help train the **next ad model**.

<p align="center">
  <img src="docs/architecture.svg" width="960" alt="The Go API and Python model server build the feed. Redpanda consumers update Redis for the next request, log events for model training and record ad charges in a separate ledger. The new model bundle returns to serving after a 5% canary." />
</p>

- **Online serving.** The [Go API](docs/adr/0001-go-online-layer.md) calls the Python model server over gRPC for FAISS retrieval and ONNX inference. Ranking, filtering and the ad auction share the same **100 ms** request budget.
- **Real-time feedback.** When a shopper clicks a notebook, a [Redpanda consumer](docs/adr/0003-when-to-add-a-message-queue.md) updates their Redis history. The next feed can show related products while excluding that notebook for 24 hours. A separate [billing service](docs/results/billing.md) charges each eligible ad click once.
- **Offline learning.** PySpark matches clicks to impressions in the PostgreSQL event log to build training samples for the [ad click model](docs/results/pctr.md). After validation and a [5% canary](docs/results/release.md), the new model scores ads in future auctions.

## Key results

The store uses simulated shoppers, advertisers, bids and budgets.

| Experiment | Result |
| --- | --- |
| [Serving](docs/results/latency.md) | At **600 requests/s**, median P99 latency was **6.0 ms** across three runs on an M4 Pro with candidate caching and no active ads. In a separate model server outage test, 96.4% of requests used fallbacks and none failed. |
| [Ad billing](docs/results/billing.md) | **487 of 487 charges** matched the simulator’s records in a 30-minute drill with crashes, broker restarts and duplicate clicks. No daily budget overruns. |
| [Ranking](docs/results/offline.md) | On Office Products, offline NDCG@10 rose from **0.119** with weighted reciprocal rank fusion (RRF) to **0.137** with LightGBM LambdaRank. |
| [Generative retrieval](docs/results/minionerec.md) | Adding MiniOneRec as a fourth source raised offline NDCG@10 by **0.017** over the same RRF baseline. A [background worker](docs/results/nearline.md) generates candidates ahead of time. |
| [Deep ranking](docs/results/deep_ranker_report.md) | Multi-task training used **130M KuaiRand impressions** and two T4 GPUs. The store’s single-task model gained **0.0036 NDCG@10** over LambdaRank offline. The [simulated A/B test](docs/results/ab_deep.md) found no significant CTR change. |
| [Releases](docs/results/release.md) | The restored model served its first page **61 ms** after the rollback request. Across three [Kubernetes rolling updates](docs/results/deploy.md), **1 of 67,482** requests failed. |
| [Shopping assistant](docs/results/agent.md) | With Claude parsing **150 test prompts**, all 428 recommendations met the annotated constraints. Code verifies prices, stock and compatibility. |

## Core design

- **Retrieval.** The home feed queries SASRec (with FAISS search), ItemCF and a popularity list in parallel, while item pages use ItemCF and bge text embeddings in pgvector. Weighted RRF (k = 60) fuses the lists. MiniOneRec adds generative retrieval: beam search over semantic IDs, constrained by a prefix tree and run ahead of time by a nearline worker.
- **Ranking.** LightGBM LambdaRank ranks candidates on 10 features (each source’s score and rank, popularity, price bucket and category overlap) and runs online as an ONNX model. The deep ranker combines DIN target attention with DCN-v2 feature crosses. On KuaiRand, MMoE predicts clicks, long views and likes together, with Platt calibration.
- **Ad auction.** Ads are ranked by eCPM = bid × pCTR and priced by generalized second price (GSP). pCTR comes from a logistic regression whose features include each item’s recent click-through rate. Before serving an ad, the API checks a budget safety margin, pacing and frequency caps, and signs the price into an HS256 token.
- **Exactly-once billing.** Each charge is deduplicated by click event ID and impression ID and written in one PostgreSQL transaction, capped at the daily budget. Lua scripts update the Redis spend counters atomically, and reconciliation checks them against the ledger every minute. Property tests cover duplicate, forged and late clicks as well as crashes.
- **Latency budget and fallbacks.** The 100 ms budget is split across stages, with circuit breakers in front of the model server and text retrieval. When a dependency times out or fails, the remaining sources or popular items fill the feed, and degraded results are never cached.
- **Experiments and releases.** Each experiment layer assigns users to buckets by a hash of their ID. Comparisons start with a sample ratio mismatch (SRM) check and report user-level bootstrap confidence intervals. Model bundles move through validation, a 5% canary and full rollout, and can roll back to the previous version within 30 minutes.
- **Training samples.** PySpark joins impressions to clicks within 30 minutes to label them, then downsamples and reweights the negatives to train the next pCTR model.
- **Shopping assistant.** Claude parses each request into structured output, and BM25 and vector search are fused with RRF. Code verifies prices, stock, categories and device compatibility; the model never picks or orders items.

## Tech stack

| Component | Technologies | Source |
| --- | --- | --- |
| Serving and events | Go · gRPC · Redpanda · Redis Lua · PostgreSQL | [serving](serving/) |
| Retrieval and ranking | SASRec · FAISS · ItemCF · LightGBM · ONNX Runtime | [model_server](model_server/) · [ml](ml/) |
| Training and generation | PySpark · PyTorch DDP · DCN-v2 · DIN · MMoE · Qwen2.5 | [deep_ranker](ml/deep_ranker/) · [minionerec](minionerec/) |
| Store and assistant | Next.js · React · FastAPI · Claude API · BM25 · pgvector | [web](web/) · [agent](agent/) |
| Deployment and monitoring | Docker Compose · kind · Helm · KEDA · Prometheus · Grafana · OpenTelemetry · Jaeger | [deploy](deploy/) · [kube](kube/) |
| Testing | Property tests (rapid) · Traffic simulator · k6 · Toxiproxy · Playwright | [billing](serving/internal/billing/) · [sim](sim/) · [loadtest](loadtest/) · [e2e](web/e2e/) |

## Quick start

Install Docker, Go, Node.js and [uv](https://docs.astral.sh/uv/). MiniOneRec generation requires Apple Silicon.

Run `make setup` once to start the infrastructure, load data and train the models. **Setup clears and reseeds the configured Redis databases.**

Start each service in a separate terminal, then open the [store](http://localhost:13000).

```bash
make serve-model  # gRPC model server, port 18081
make serve-api    # Go API, port 18080
make serve-web    # Store, port 13000
make serve-agent  # Optional assistant, port 18083 (rules by default)
```

Run `make test` for Python and Go tests or `make e2e` for the browser test with the store running. Monitor requests in [Grafana](http://localhost:13001) and [Jaeger](http://localhost:16686).

## Docs

[How it works](docs/architecture.md) · [Architecture decisions](docs/adr/) · [Design log (Chinese)](docs/design.md) · [All reports](docs/results/)

<details>
<summary>Experiments and commands</summary>

| Topic | Reports | Example commands |
| --- | --- | --- |
| Serving | [Latency and fallback](docs/results/latency.md) · [ANN](docs/results/ann.md) | `make load` · `make ann` |
| Ads | [Billing](docs/results/billing.md) · [pCTR](docs/results/pctr.md) | `make billing` |
| Models | [Offline](docs/results/offline.md) · [Release](docs/results/release.md) · [A/B](docs/results/ab.md) | `make eval` · `make release-drill` · `make ab` |
| Kubernetes | [Rollouts and autoscaling](docs/results/deploy.md) | `make kind-up` then `make deploy-runs` |
| KuaiRand | [Baselines](docs/results/deep_ranker.md) · [Ablations](docs/results/deep_ranker_ablation.md) · [Two GPUs](docs/results/deep_ranker_scale.md) | `make kuairand-deep` |
| Deep ranker in the store | [Release](docs/results/release_deep.md) · [A/B](docs/results/ab_deep.md) · [Load](docs/results/latency_deep.md) | `make ab AB_TEST=deep` |

See the [Makefile](Makefile) for prerequisites and additional targets.

</details>

## Data and license

[MIT](LICENSE) · [Third-party notices](licenses/). Datasets and checkpoints are downloaded separately.

<details>
<summary>Data sources, citations and model licenses</summary>

- `make data` downloads and verifies [Amazon Review Data (2018)](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) (Office Products, research use only). Preprocessing and splits follow [MiniOneRec](https://github.com/AkaliKong/MiniOneRec).
- `make kuairand` downloads and verifies [KuaiRand](https://zenodo.org/records/10439422) (CC BY 4.0).
- [SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch) and MiniOneRec use Apache-2.0. RecLoop adapts SASRec, [patches MiniOneRec for Apple Silicon](minionerec/evaluate.py.patch) and reuses its prefix tree and generation call in [engine.py](minionerec/engine.py).
- `make data-weights` fetches the MiniOneRec checkpoint (Qwen2.5-1.5B-Instruct, Apache-2.0). Text embeddings use [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT).

> Jianmo Ni, Jiacheng Li and Julian McAuley. Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects. EMNLP 2019.

> Chongming Gao et al. KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. CIKM 2022.

</details>
