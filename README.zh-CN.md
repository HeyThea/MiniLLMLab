# MiniLLMLab

[English](README.md) | **简体中文** · [设计方案](docs/design/framework-design.md) · [运行指南](docs/framework-quickstart.md) · [实验记录](docs/experiments/README.md)

**MiniLLMLab 是一个面向本地学习与可复现实验的模块化大语言模型框架。** 固定数据与预算，每次替换一个组件，观察模型效果和计算成本如何变化。

**当前版本 v0.2.0** 已统一文本微调与 Amazon 商品推荐。**v0.3.0 开发中**，同一配方已能切换全参数微调和 LoRA，或用循环小模型验证权重共享。

## 整体设计

学习路线（Track）按主题组织实验配方（Recipe）。每份配方指定数据、任务、模型和预算，可从命令行或 Python API 运行。

```text
Recipe → Experiment
         ├── Pipeline             组合任务变换与模型，执行训练和预测
         │   └── SFT              组合模型结构、参数适配和生成策略
         ├── RunContext           管理设备、精度和随机种子
         ├── EvaluationProtocol   核对样本顺序，计算任务指标
         └── ArtifactStore        保存并校验配置、检查点、预测和指标
```

**商品标题能改善下一商品预测吗？** 用 `ExperimentGroup` 批量运行三组[标题对齐实验](docs/experiments/alignment-20261224/report.md)，分别固定更新次数和推荐样本曝光量，按相同随机种子配对比较。

## 迭代路线

v0.4.0 起为计划版本。先完善训练与实验管理，再扩展学习路线，最后稳定公共接口。详见[设计里程碑](docs/design/framework-design.md#82-按可验收里程碑推进)。

| 版本 | 迭代重点 | 验收目标 |
|---|---|---|
| [v0.1.0 · 已完成](docs/experiments/framework-20261225/report.md) | 共享监督微调（SFT） | 文本与推荐小模型重载后复现原预测 |
| [**v0.2.0 · 当前**](docs/experiments/rec-migration-20261226/report.md) | Amazon 推荐与多种子消融 | 小模型迁移前后，4,533 条测试样本的 Top-10 排序一致 |
| [**v0.3.0 · 开发中**](docs/experiments/adaptation-20261226/report.md) | 模型扩展与 LoRA | 对比全参数与 LoRA 的成本和效果，核验商品语义 ID（SID）嵌入更新 |
| v0.4.0 | 管线保存与断点续训 | 恢复模型、优化器和数据进度，核对续训与连续训练结果 |
| v0.5.0 | 预算约束下的参数搜索 | 隔离各次试验，在给定预算内只用验证集选参 |
| v0.6.0 | 检索增强生成（RAG） | 固定生成模型，评估检索对答案正确率和引用准确性的影响 |
| v0.7.0 | 偏好学习（DPO） | 对比 SFT 与 DPO 的偏好胜率及独立任务表现 |
| v0.8.0 | 生成效率与推理 | 测量前缀缓存收益，对比 Best-of-N 与单次生成，研究 Looped Transformer 的计算深度与效果 |
| v0.9.0 | 强化学习与推荐 Agent | 验证 GRPO 的策略更新，比较单步与多步推荐的成功率及工具调用成本 |
| **v1.0.0** | 稳定版 | 稳定 Python API、CLI、配置和产物格式，在已验证的设备上复现核心配方 |

## 快速开始

在仓库根目录使用 Python 3.10+（推荐 3.12）。安装依赖后，以下小模型实验可离线运行。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train]"

minillmlab doctor --device auto
minillmlab recipes
minillmlab run --recipe text_sft_tiny --output-dir outputs/lab/text
minillmlab verify outputs/lab/text
```

每次运行请使用新目录。查看 `metrics.json` 获取验证指标。换用 `rec_sft_tiny` 可检查推荐流程。加上 `--adaptation lora` 即可切换微调方式。详见[模型与生成配置](docs/framework-quickstart.md#模型适配与生成)。两个 tiny 配方均用随机小模型验证流程，结果仅供调试。

| Amazon 配方 | 数据与预算 |
|---|---|
| `rec_sft_local` | 24 条训练记录，更新 2 次，适合检查本地环境 |
| `rec_sft_baseline` | 冻结 3,000 条训练记录，更新 375 次，用于基线对照 |

按[模型准备指南](docs/mac-running.md)缓存 Qwen2.5-0.5B 后运行下例。`run` 默认只训练和验证，`--evaluate-test` 启用最终测试。`--dry-run` 仅预览批量实验计划。

```bash
minillmlab run --recipe rec_sft_local --evaluate-test --output-dir outputs/lab/rec-local
minillmlab compare outputs/lab/rec-local --output-dir outputs/lab/rec-check
minillmlab alignment-ablation --dry-run
```

CPU 和 Apple MPS 已通过小模型验证。NVIDIA CUDA 已实现设备选择与运行前检查，仍待真机验收。

<details>
<summary>开发测试与旧版本迁移</summary>

[项目结构](docs/project-structure.md)说明模块职责。[学习总览](docs/learning/README.md)介绍推荐实验原理。请分进程运行应用与 SID 测试，避免 PyTorch 和 FAISS 的 OpenMP 冲突。

```bash
python -m pip install -e ".[train,dev,faiss,sid]"
python -m pytest tests
python -m pytest sid_generation/tests
```

旧命令 `minimaconerec`、`minionerec` 和 `python mac.py` 仍可用。迁移旧环境时，请先卸载旧发行包，再安装 MiniLLMLab，以免旧包卸载器删除共用命令入口。

</details>

## 来源与致谢

项目源于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)，原有代码与研究成果归原作者。楚然维护[本项目的扩展](docs/my-changes.md)。详见[致谢](ACKNOWLEDGEMENTS.md)、[上游介绍与引用](README.upstream.md)及[许可证](LICENSE)。
