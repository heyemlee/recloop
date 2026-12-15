<div align="center">

# RecLoop

**一套能在单台笔记本电脑上运行的推荐与广告投放系统。**

RecLoop 用 Go API 和 Python 排序模型为办公用品商城提供个性化推荐。系统通过竞拍分配广告位，每次有效点击只计费一次。用户行为经事件流回到训练，新模型经校验和灰度后上线，形成闭环。导购助手会对照商品目录核验推荐结果。

[![Go](https://img.shields.io/badge/Go-1.27-00ADD8?style=flat-square&logo=go&logoColor=white)](serving/go.mod)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](ml/pyproject.toml)
[![Next.js](https://img.shields.io/badge/Next.js-16-000000?style=flat-square&logo=nextdotjs&logoColor=white)](web/package.json)
[![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18_%2B_pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white)](deploy/docker-compose.yml)
[![Redis](https://img.shields.io/badge/Redis-8-FF4438?style=flat-square&logo=redis&logoColor=white)](deploy/docker-compose.yml)
[![Redpanda](https://img.shields.io/badge/Redpanda-Kafka_API-E2401B?style=flat-square)](deploy/docker-compose.yml)
[![Kubernetes](https://img.shields.io/badge/Kubernetes-kind_%2B_Helm-326CE5?style=flat-square&logo=kubernetes&logoColor=white)](deploy/helm)
[![CI](https://github.com/heyemlee/recloop/actions/workflows/ci.yml/badge.svg)](https://github.com/heyemlee/recloop/actions/workflows/ci.yml)

[系统架构](#系统架构) · [关键结果](#关键结果) · [核心设计](#核心设计) · [技术栈](#技术栈) · [快速启动](#快速启动) · [项目文档](#项目文档) · [English](README.md)

</div>

<p align="center">
  <img src="docs/demo.webp" width="960" alt="切换用户后，首页推荐随之变化。Show Insights 展示召回耗时、LightGBM 排序、用户历史和实验分组。演示随后展示单品得分、pgvector 相似商品检索、导购对墨盒兼容性和预算的核验，以及示例广告报表中实际与预测点击率的对比。" />
  <br>
  <sub>20 秒 · 1.5 倍速 · 用 Show Insights 查看推荐排序和导购筛选过程，再对比示例广告报表中的实际与预测点击率。</sub>
</p>

## 系统架构

<p align="center">
  <img src="docs/architecture.svg" width="900" alt="Go API 通过 gRPC 调用 Python 模型服务。Redpanda 将点击事件分发给用户状态、日志和计费服务。Spark 从日志生成下一版模型的训练样本。" />
</p>

- **蓝色 · 推荐请求**　[Go API](docs/adr/0001-go-online-layer.md) 并行调用 SASRec、ItemCF 和热门商品三路召回。召回、融合、排序和广告二价竞拍共用 100 毫秒的时间预算。
- **青绿色 · 点击事件**　[Redpanda 消费者](docs/adr/0003-when-to-add-a-message-queue.md) 更新 Redis 中的用户状态，将事件写入 PostgreSQL。计费服务验证价格签名后，在数据库事务中按曝光 ID 对扣费去重。
- **紫色 · 模型训练**　Spark 从日志拼接训练样本。Go API 和 Python 模型服务校验模型包后，先向 5% 的用户灰度发布，再全量上线。

## 关键结果

商城中的用户行为、广告主、出价和预算均为模拟数据。

| 实验 | 结果 |
| --- | --- |
| [在线服务](docs/results/latency.md) | **每秒 600 个请求，P99 为 6.0 毫秒**（M4 Pro，开启候选缓存，无在投广告，取三次压测的中位数）。另一次测试中，断开模型服务后，96.4% 的请求降级，失败率为 0%。 |
| [广告计费](docs/results/billing.md) | 30 分钟内多次终止计费进程、重启消息代理并注入重复点击。**487 笔扣费全部与模拟器记录一致**，没有广告活动超出日预算。 |
| [商品排序](docs/results/offline.md) | 在办公用品测试集上，加权倒数排名融合（RRF）的 NDCG@10 为 **0.119**，用 LightGBM LambdaRank 重排后提高到 **0.137**。 |
| [生成式召回](docs/results/minionerec.md) | 以同一 RRF 结果为基线，加入 MiniOneRec 作为第四路召回后，离线 NDCG@10 **提高 0.017**。候选商品由[后台任务](docs/results/nearline.md)提前生成。 |
| [深度排序](docs/results/deep_ranker_report.md) | 多任务训练使用两块 T4 和 **1.3 亿条 KuaiRand 曝光记录**。商城的单任务版本比 LambdaRank 的离线 NDCG@10 **高 0.0036**，[模拟 A/B 测试](docs/results/ab_deep.md)中点击率无显著差异。 |
| [模型发布](docs/results/release.md) | 从发起回滚到旧版模型再次返回首个页面，耗时 **61 毫秒**。三次 [Kubernetes 滚动更新](docs/results/deploy.md)期间，**67,482 个请求中有 1 个失败**。 |
| [导购助手](docs/results/agent.md) | 使用 Claude 解析 **150 条测试请求**，程序核对价格、库存和兼容性。展示的 428 项推荐均满足对应的标注约束。 |

## 核心设计

- **多路召回**：首页并行调用 SASRec 序列模型（FAISS 检索）、ItemCF 和热门榜，商品页改用 ItemCF 和 bge 文本向量（pgvector），结果按加权 RRF（k = 60）融合。MiniOneRec 用语义 ID 和前缀树约束的束搜索做生成式召回，由近线任务提前生成。
- **排序**：LightGBM LambdaRank 使用 10 个特征（各路召回的分数和名次、热度、价格档、类目重合度），导出为 ONNX 在线推理。深度排序结合 DIN 目标注意力和 DCN-v2 特征交叉；在 KuaiRand 上再用 MMoE 同时预测点击、长播和点赞，并做 Platt 校准。
- **广告竞拍**：按 eCPM = 出价 × pCTR 排序，按广义二价（GSP）计费。pCTR 由逻辑回归预测，特征包含商品近期点击率。投放前检查预算安全边际、匀速投放和频次上限，成交价写入 HS256 签名令牌。
- **精确一次计费**：按点击事件 ID 和曝光 ID 两层去重，扣费在同一个 PostgreSQL 事务内完成，且不超过日预算。Redis 里的花费计数用 Lua 原子更新，每分钟与账本对账。属性测试覆盖重复、伪造、过期点击和进程崩溃。
- **延迟预算与降级**：100 毫秒总预算按阶段分配，模型服务和文本召回前设熔断器。依赖超时或出错时，用其余召回结果或热门商品兜底，降级结果不写入缓存。
- **实验与发布**：每层实验按用户 ID 哈希分桶，比较前先做 SRM（分流比例）检查，置信区间用用户级 bootstrap。模型包依次经过校验、5% 灰度和全量发布，30 分钟内可回滚到上一版。
- **训练样本**：PySpark 将曝光与 30 分钟内的点击关联生成标签，负样本按比例下采样并加权，用于训练下一版 pCTR。
- **导购助手**：Claude 以结构化输出解析需求，BM25 和向量检索经 RRF 混合搜索。价格、库存、类目和设备兼容性均由代码核验，模型不负责挑选或排序商品。

## 技术栈

| 模块 | 技术 | 源码 |
| --- | --- | --- |
| 在线服务与事件 | Go · gRPC · Redpanda · Redis Lua · PostgreSQL | [serving](serving/) |
| 召回与排序 | SASRec · FAISS · ItemCF · LightGBM · ONNX Runtime | [model_server](model_server/) · [ml](ml/) |
| 训练与生成 | PySpark · PyTorch DDP · DCN-v2 · DIN · MMoE · Qwen2.5 | [deep_ranker](ml/deep_ranker/) · [minionerec](minionerec/) |
| 商城与导购 | Next.js · React · FastAPI · Claude API · BM25 · pgvector | [web](web/) · [agent](agent/) |
| 部署与监控 | Docker Compose · kind · Helm · KEDA · Prometheus · Grafana · OpenTelemetry · Jaeger | [deploy](deploy/) · [kube](kube/) |
| 测试 | 属性测试（rapid）· 流量模拟器 · k6 · Toxiproxy · Playwright | [billing](serving/internal/billing/) · [sim](sim/) · [loadtest](loadtest/) · [e2e](web/e2e/) |

## 快速启动

安装 Docker、Go、Node.js 和 [uv](https://docs.astral.sh/uv/)。MiniOneRec 的生成步骤需要 Apple 芯片。

首次运行 `make setup`，启动基础服务、导入数据并训练模型。**此命令会清空并重新初始化配置指向的 Redis 数据库。**

在不同终端中分别启动以下服务，然后打开[商城](http://localhost:13000)。

```bash
make serve-model  # gRPC 模型服务，端口 18081
make serve-api    # Go API，端口 18080
make serve-web    # 商城，端口 13000
make serve-agent  # 可选的导购助手，端口 18083，默认使用规则解析
```

运行 `make test` 执行 Python 和 Go 测试。商城运行时可用 `make e2e` 做浏览器测试。通过 [Grafana](http://localhost:13001) 和 [Jaeger](http://localhost:16686) 查看监控与调用链。

## 项目文档

[工作原理](docs/architecture.md) · [架构决策](docs/adr/) · [中文设计与决策记录](docs/design.md) · [全部报告](docs/results/)

<details>
<summary>实验报告与命令</summary>

| 主题 | 报告 | 命令示例 |
| --- | --- | --- |
| 在线服务 | [延迟与降级](docs/results/latency.md) · [ANN](docs/results/ann.md) | `make load` · `make ann` |
| 广告 | [计费](docs/results/billing.md) · [点击率预估](docs/results/pctr.md) | `make billing` |
| 模型 | [离线评估](docs/results/offline.md) · [发布](docs/results/release.md) · [A/B 测试](docs/results/ab.md) | `make eval` · `make release-drill` · `make ab` |
| Kubernetes | [滚动更新与自动扩缩容](docs/results/deploy.md) | 先 `make kind-up`，再 `make deploy-runs` |
| KuaiRand | [基线](docs/results/deep_ranker.md) · [消融实验](docs/results/deep_ranker_ablation.md) · [双 GPU 训练](docs/results/deep_ranker_scale.md) | `make kuairand-deep` |
| 商城深度排序 | [发布](docs/results/release_deep.md) · [A/B 测试](docs/results/ab_deep.md) · [压测](docs/results/latency_deep.md) | `make ab AB_TEST=deep` |

各实验的前置条件和其他命令见 [Makefile](Makefile)。

</details>

## 数据与许可

[MIT 许可证](LICENSE) · [第三方许可声明](licenses/)。数据集与模型权重需单独下载。

<details>
<summary>数据来源、论文引用与模型许可</summary>

- `make data` 下载并校验 [Amazon Review Data（2018）](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/) 办公用品数据，仅供研究使用。预处理和数据划分沿用 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 的方案。
- `make kuairand` 下载并校验 [KuaiRand](https://zenodo.org/records/10439422)（CC BY 4.0）。
- [SASRec.pytorch](https://github.com/pmixer/SASRec.pytorch) 和 MiniOneRec 均采用 Apache-2.0 许可。RecLoop 改编了 SASRec，为 MiniOneRec 提供 [Apple 芯片适配补丁](minionerec/evaluate.py.patch)，并在 [engine.py](minionerec/engine.py) 中复用其前缀树和生成调用代码。
- `make data-weights` 下载 MiniOneRec 权重（基于 Qwen2.5-1.5B-Instruct，Apache-2.0）。文本向量使用 [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)（MIT）生成。

> Jianmo Ni, Jiacheng Li and Julian McAuley. Justifying Recommendations using Distantly-Labeled Reviews and Fine-Grained Aspects. EMNLP 2019.

> Chongming Gao et al. KuaiRand: An Unbiased Sequential Recommendation Dataset with Randomly Exposed Videos. CIKM 2022.

</details>
