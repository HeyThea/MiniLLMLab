# MiniLLMLab 项目结构

项目按三层组织：源码负责可运行的实现，学习文档解释核心问题，实验目录保存可复核的结果。读者从 [README](../README.md) 进入 [学习总览](learning/README.md)，再按需要查看实验依据和源码。

发行包和推荐 CLI 为 `minillmlab`，通用框架与推荐实验均位于 `src/minillmlab/`。旧包仅转发命令和导入。个人修改与上游来源见 [个人修改说明](my-changes.md)和[致谢](../ACKNOWLEDGEMENTS.md)。

## 目录与阅读职责

```text
MiniLLMLab/
├── README.md                 # 项目目标、核心问题、当前结论、快速运行
├── src/
│   ├── minillmlab/          # 组件、数据角色、Pipeline、任务、SFT、Experiment、recipes
│   ├── minimaconerec/       # 旧模块入口
│   └── minionerec/          # 旧命令与模块导入兼容层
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

从 [CLI](../src/minillmlab/cli.py) 或 [Python 配方](../src/minillmlab/recipes.py) 进入实验。
[Experiment](../src/minillmlab/experiment.py) 调用估计器的保存和重载接口，并在发布前核对验证预测。
[ExperimentGroup](../src/minillmlab/group.py) 固定计划、隔离进程并保存各阶段日志。标题消融的样本与预算由[推荐实验模块](../src/minillmlab/recommendation/alignment.py)核对。

```
src/minillmlab/
├── core.py, pipeline.py, registry.py   # 组件、数据角色、变换路由和本地注册表
├── device.py, context.py               # 设备探针、精度策略和单次运行环境
├── encoding.py, tasks.py, sft.py       # 监督编码、文本模板和共享估计器
├── models/                             # ModelSpec、HF 加载和单层循环验证模型
├── adaptation/                         # 全参数、LoRA 和指定词表行训练
├── inference/                          # 文本与受限生成、缓存能力检查
├── training/                           # 训练引擎、单设备隔离、曝光统计与推理检查点
├── artifacts.py, evaluation.py         # 原子发布、文件校验和预测身份检查
├── experiment.py, group.py             # 单次实验与批量执行
├── cli.py, recipes.py                  # 命令和配方入口
└── recommendation/
    ├── configs/, config.py             # 内置 YAML 和推荐配置校验
    ├── prepare.py, prompts.py, task.py # 样本选择、提示和任务变换
    ├── catalog.py, initialization.py, modeling.py  # SID 编号、初始化和监督
    ├── adapters.py, recipe.py          # 构造器、解码器、评估器和独立测试
    ├── evaluation.py, metrics.py, compare.py  # 生成、指标和同协议比较
    ├── alignment.py                    # 多 seed 消融计划、预算审计和配对汇总
    └── cli.py, training.py             # 分阶段命令与旧产物格式
```

推荐与文本共用训练引擎。旧包的模块别名指向同一个实现，已有检查点仍可按原格式读取。使用示例见[框架指南](framework-quickstart.md#真实推荐实验)。

| 核心问题 | 核心实现 | 验证入口 |
|---|---|---|
| [模型如何根据用户历史预测下一商品？](learning/01-pipeline.md) | [任务与编码](../src/minillmlab/recommendation/prompts.py)、[SFT](../src/minillmlab/sft.py) | [应用测试](../tests/test_mac.py)、[实施验收](experiments/acceptance-20261222/report.md) |
| [为什么 loss 下降，推荐仍可能零命中？](learning/02-sid.md) | [编号与初始化](../src/minillmlab/recommendation/initialization.py)、[固定数据准备](../src/minillmlab/recommendation/prepare.py) | [初始化测试](../tests/test_sft_initialization.py)、[初始化实验](experiments/new289-20261222/report.md) |
| [模型是否超过热门推荐，历史是否影响预测？](learning/03-evaluation.md) | [解码与预测核验](../src/minillmlab/recommendation/evaluation.py)、[指标](../src/minillmlab/recommendation/metrics.py) | [完整测试](experiments/unified-20261222/report.md)、[历史消融](experiments/acceptance-20261222/history-ablation/report.md) |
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
