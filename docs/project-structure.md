# MiniLLMLab 项目结构

项目按三层组织：源码负责可运行的实现，学习文档解释核心问题，实验目录保存可复核的结果。读者从 [README](../README.md) 进入 [学习总览](learning/README.md)，再按需要查看实验依据和源码。

发行包和推荐 CLI 为 `minillmlab`，通用框架位于 `src/minillmlab/`。`src/minimaconerec/` 保留旧模块入口，推荐链路与共用 Runtime/SFT 引擎位于 `src/minionerec/`。个人修改与上游来源见 [个人修改说明](my-changes.md)和[致谢](../ACKNOWLEDGEMENTS.md)。

## 目录与阅读职责

```text
MiniLLMLab/
├── README.md                 # 项目目标、核心问题、当前结论、快速运行
├── src/
│   ├── minillmlab/          # 组件、数据角色、Pipeline、任务、SFT、Experiment、recipes
│   ├── minimaconerec/       # 旧模块入口
│   └── minionerec/          # 推荐实现及共用 Runtime/SFT 引擎
├── configs/                 # 基线、最小验收与对齐实验配置
├── scripts/                 # 批量实验与结果汇总
├── tests/                   # 应用与实验合同验证
├── data/baselines/          # 冻结样本、映射与指纹
├── docs/
│   ├── learning/            # 四个核心问题、结论和复现入口
│   ├── experiments/         # 按批次归档报告、CSV、JSON与来源
│   ├── mac-running.md       # 环境安装和命令说明
│   ├── project-structure.md # 本文：职责与保存规则
│   ├── my-changes.md        # 个人贡献与上游来源
│   └── minionerec-mac-learning.md # 早期学习记录
├── sid_generation/          # 既有 SID 算法、说明与独立测试
├── rq/                      # 既有量化实现
└── outputs/                 # 本地运行产物，Git 忽略
```

根目录的历史训练、评估脚本继续提供兼容入口。源码和数据路径保持稳定，便于复用已有配置、checkpoint 和实验指纹。

| 读者的目的 | 入口 | 进一步核对 |
|---|---|---|
| 理解问题与当前结论 | [学习总览](learning/README.md) | 四篇学习章节 |
| 理解实现 | 下方的模块边界 | 源码与对应测试 |
| 运行与复现 | [Mac 运行指南](mac-running.md) | 配置、脚本、冻结样本 |
| 核对实验结果 | [实验索引](experiments/README.md) | 报告、聚合 CSV、JSON 和来源指纹 |
| 区分个人工作与继承实现 | [个人修改说明](my-changes.md) | [上游 README](../README.upstream.md) |

## 模块边界

新框架的 `core.py` 定义组件与数据契约，`pipeline.py` 负责训练/验证路由，
`tasks.py` 转换任务，`sft.py` 管理通用模型，`experiment.py` 负责产物生命周期，
`recipes.py` 注册已实现配方与后续 Track。使用示例见[框架指南](framework-quickstart.md)。
新旧 SFT 共用 `minionerec/training/engine.py`，保留原来的加权损失与实际曝光统计。

```text
src/minionerec/
├── cli.py
├── configs/
├── core/          # 配置、设备、随机种子、计时、产物清单
├── data/          # 输入验证、固定抽样、共享提示词、监督标签
├── sid/           # SID 目录、编号、初始化与生成器适配
├── training/      # SFT 和实际训练计数
└── evaluation/    # 解码、指标、基线、配对对比、历史消融
```

CLI 负责调度流程；`core` 负责通用运行能力，其配置校验复用 `data/tasks.py` 中的任务名称。数据、训练和评估共同读取同一份 SID 目录。指标重算不加载模型，SID 算法调用使用独立进程。

| 核心问题 | 核心实现 | 验证入口 |
|---|---|---|
| [模型如何根据用户历史预测下一商品？](learning/01-pipeline.md) | [任务与编码](../src/minionerec/data/tasks.py)、[SFT](../src/minionerec/training/sft.py) | [应用测试](../tests/test_mac.py)、[实施验收](experiments/acceptance-20261222/report.md) |
| [为什么 loss 下降，推荐仍可能零命中？](learning/02-sid.md) | [编号与初始化](../src/minionerec/sid/initialization.py)、[固定数据准备](../src/minionerec/data/prepare.py) | [初始化测试](../tests/test_sft_initialization.py)、[初始化实验](experiments/new289-20261222/report.md) |
| [模型是否超过热门推荐，历史是否影响预测？](learning/03-evaluation.md) | [解码与预测核验](../src/minionerec/evaluation/runner.py)、[指标](../src/minionerec/evaluation/metrics.py) | [完整测试](experiments/unified-20261222/report.md)、[历史消融](experiments/acceptance-20261222/history-ablation/report.md) |
| [标题辅助监督能否改善下一商品推荐？](learning/04-title-alignment.md) | [三组配置](../configs/alignment_a_main.yaml)、[批量脚本](../scripts/run_alignment_ablation.py) | [对齐实验测试](../tests/test_alignment_ablation.py)、[正式报告](experiments/alignment-20261224/report.md) |

## 学习章节与实验归档

学习章节按“问题与初始判断 → 代码机制与最小验证 → 对照实验 → 实验结果 → 结论与边界 → 复现与来源”组织，末尾提供自检题。保留失败实验及被实验修正的判断，讲清学习过程。

实验按主题和日期归档，例如 `docs/experiments/alignment-20261224/`。报告解释实验，CSV 提供聚合表，JSON 保存逐 seed 指标、实际预算和来源指纹。学习章节引用这些记录；日期索引负责追溯批次。

新增实验后，先写入对应批次的报告与结构化结果，再更新学习章节和总览。已经发布的历史结果保持原始口径；发生纠正时应说明原因与新的证据。历史重评、复用 checkpoint、跨预算共享结果均需明确标注。

## 必须保留的实验合同

- 分开记录 SID 编号方案和初始化方式；tokenizer 新增 token 数与模型实际新增行数分开统计。
- 记录数据抽样 seed 和模型 seed；固定验证、测试样本及其顺序。
- 训练与推理共用提示词函数；历史结果保留其原始提示词口径。
- 记录实际样本曝光、更新步数、训练轮数和有效 batch size。
- 同时输出 HR@1、HR@10、NDCG@10、候选合法性、候选覆盖及命中集中度。
- 比较前核对样本、目标、目录和候选过滤规则；选参只使用验证集。
- CUDA 峰值、MPS 当前分配、MPS 驱动分配、进程 RSS 分开命名，内存单位为 MiB。

每次实验保存生效配置、环境与源码指纹、样本 ID、SID 诊断、逐样本预测、指标及报告。最小链路验证不要求短训练超过热门基线；效果结论需要完整测试和多 seed。

测试分为应用测试与 SID 算法测试，使用独立进程；`pytest` 默认选择应用测试。SID CLI 也通过独立子进程调用生成器，避免本机 PyTorch 与 FAISS 的 OpenMP 运行库冲突。

## 证据保存

| 内容 | 保存位置 | 用途 |
|---|---|---|
| 源码、测试、配置、批量脚本 | 对应源码目录 | 复现实现与验证规则 |
| 冻结样本、SID 映射与数据指纹 | `data/baselines/` | 核对训练记录及数据来源 |
| 学习章节、报告、CSV、聚合 JSON | `docs/` | 读者理解与结果核对 |
| 权重、完整预测、日志、临时监控产物 | 本地 `outputs/` | 原始取证，按来源指纹追溯 |
| 虚拟环境、模型缓存、构建产物 | 工作区外的本地缓存 | 避免混入源码与文档 |

新读者可运行源码和配置复现实验；仓库内的聚合文件用于核对已发布数值，哈希用于追溯本地原始产物。仅有聚合指标不能独立重算每条样本的预测，完整预测需另行取得或重新生成。
