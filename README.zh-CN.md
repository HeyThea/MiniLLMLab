# MiniLLMLab

[English](README.md) | **简体中文**

**面向个人学习与可复现实验的模块化 LLM 实验室，支持在 CPU、Apple MPS 和 NVIDIA CUDA 上运行。** MiniLLMLab 从基于 MiniOneRec 的生成式推荐实验出发，逐步增加可复用组件、任务适配器与实验记录。

框架提供统一的参数管理、组件克隆、训练与预测接口：通过 `Pipeline` 组合任务变换与模型，通过 `Experiment` 记录执行并发布经过核验的产物。普通文本和推荐任务共用 SFT 训练引擎与设备运行策略。当前是[完整框架设计方案](docs/design/framework-design.md)的早期实现，尚未覆盖全部路线。

当前 SFT 和评估 CLI 已支持设备自动选择、显式 `cuda:N`，以及设备／精度／attention 的运行前检查。CPU、MPS 已通过小模型训练、保存重载和解码测试；CUDA 实现与硬件测试已补齐，NVIDIA 真机验收仍待完成。

本仓库的个人改动由楚然维护。MiniLLMLab 源于 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec)，继承代码与研究贡献的原创归属仍属于原作者。详见[致谢](ACKNOWLEDGEMENTS.md)、保留的[上游介绍与引用](README.upstream.md)和[许可证](LICENSE)。早期本地实验使用 MiniMacOneRec 名称。

## 当前可用范围

| 范围 | 已实现 | 后续计划 |
|---|---|---|
| 组件与数据 | 仅复制配置的 clone、具名管线参数、schema/角色检查、来源记录级切分检查、Transformer 仅在训练集 fit | 通用能力注册表、更丰富的 DatasetBuilder |
| 任务与训练 | 普通文本和 SID 推荐共享全参数 SFT；两个离线 tiny 配方 | LoRA、恢复训练、DPO/GRPO |
| 实验 | 请求/生效配置、指纹、实际预算、验证预测、显式最终测试、保存重载验证、原子发布 | BudgetedSearch、通用 Pipeline 状态持久化 |
| 设备 | PyTorch CPU/MPS/CUDA 选择与运行前检查；CPU/MPS 小模型验收 | NVIDIA 真机验收、MLX 引擎 |

## 学习路线与实验配方

| 学习路线 | 当前可运行配方 | 后续计划 |
|---|---|---|
| 基础与适配 | `text_sft_tiny`：文本监督微调 | LoRA、恢复训练 |
| 生成式推荐与 Agent | `rec_sft_tiny`：SID 推荐与目录约束解码 | 推荐环境、Agent 工具 |
| 生成效率 | 暂无 | 量化、前缀缓存、推测解码 |
| 决策与强化学习 | 暂无 | DPO、GRPO、PPO |
| 检索与记忆 | 暂无 | BM25、混合检索、RAG |
| 推理与测试时计算 | 暂无 | Best-of-N、自一致性、验证器 |

在终端执行 `minillmlab recipes` 可查看配方索引；用法与 Python API 见[框架使用指南](docs/framework-quickstart.md)。

## 离线快速开始

使用 Python 3.10+（已验证 3.12），在仓库根目录执行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train]"

minillmlab doctor --device auto
minillmlab recipes
minillmlab run --recipe text_sft_tiny --device auto --output-dir outputs/lab/text
minillmlab run --recipe rec_sft_tiny --device auto --output-dir outputs/lab/rec
minillmlab verify outputs/lab/rec
```

依赖安装后，这两个配方无需联网或下载预训练权重：在本地创建随机初始化的单层 Qwen2 和字节 tokenizer。两次参数更新用于检查机制和产物流程，**不能据此判断模型效果**。默认只使用训练集和验证集；添加 `--evaluate-test` 才显式执行最终测试。每次运行使用新输出目录。产物包含 `experiment.json`、`training.json`、`metrics.json`、逐样本预测和推理用 `checkpoint/`；失败记录保留在同级 `.incomplete` 目录。

发行包和推荐命令现为 `minillmlab`，也可用 `python -m minillmlab`。旧 `minimaconerec`、`minionerec` 和 `python mac.py` 推荐命令继续兼容，已有缓存和配置可继续使用。迁移安装过旧发行包的环境时，应**先**卸载 `minimaconerec`/`minionerec`，再安装 MiniLLMLab，避免旧包卸载器删除共用命令入口。

## 从推荐实验学习核心问题

主链路：时序交互数据 → 商品 SID → 监督微调 → 商品目录约束解码 → 推荐指标。

从[学习总览](docs/learning/README.md)了解监督位置、SID 初始化、推荐评估与标题辅助任务；详细结果和对照实验见[实验索引](docs/experiments/README.md)。复现已有 Qwen 推荐链路的模型准备、配置与命令见[运行指南](docs/mac-running.md)。

## 开发与验证

源码职责见[项目结构](docs/project-structure.md)。安装开发依赖后，分别运行应用与 SID 测试：

```bash
python -m pip install -e ".[train,dev,faiss,sid]"
python -m pytest tests
python -m pytest sid_generation/tests
```

两组测试使用独立进程，避免 PyTorch 与 FAISS 的 OpenMP 冲突。当前验证范围见[框架验收报告](docs/experiments/framework-20261225/report.md)。

## 贡献与致谢

本项目的扩展涵盖模块化框架、多设备适配、实验验证与学习文档，详见[个人修改说明](docs/my-changes.md)。MiniOneRec 的来源、原作者贡献与引用见[致谢](ACKNOWLEDGEMENTS.md)及[上游 README](README.upstream.md)。
