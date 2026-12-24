# MiniMacOneRec

基于 MiniOneRec 的个人学习与实验项目，在 Apple Silicon 上复现生成式推荐，记录从代码理解、正确性验证到对照实验和结论修正的过程。

本仓库的个人改动由楚然维护。原始模型、算法和论文来自 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 及其贡献者；原项目介绍与引用保存在 [README.upstream.md](README.upstream.md)，许可证保存在 [LICENSE](LICENSE)。

## 从核心问题开始阅读

主链路：时序交互数据 → 商品 SID → 监督微调 → 商品目录约束解码 → 推荐指标。

| 顺序 | 核心问题与阅读入口 | 验证与实验内容 |
|---|---|---|
| 1 | [模型如何根据用户历史预测下一商品？](docs/learning/01-pipeline.md) | 训练标签、监督位置与目录解码 |
| 2 | [为什么 loss 下降，推荐仍可能零命中？](docs/learning/02-sid.md) | SID 编号、初始化对照与候选集中度 |
| 3 | [模型是否超过热门推荐，历史是否影响预测？](docs/learning/03-evaluation.md) | 同样本基线、完整测试与历史消融 |
| 4 | [标题辅助监督能否改善下一商品推荐？](docs/learning/04-title-alignment.md) | 三组任务与两种训练预算对照 |

每章按“问题与初始判断 → 代码机制与最小验证 → 对照实验 → 结果 → 结论与边界 → 复现”展开。[学习总览](docs/learning/README.md)汇总当前结论和仍待验证的问题；[实验索引](docs/experiments/README.md)提供报告、聚合指标与来源指纹。

## 当前结论

以下结论截至 2026-12-24，适用于各自记录的数据、模型和预算。

| 主题 | 结果与结论 | 证据 |
|---|---|---|
| 链路正确性 | 已完成真实 Qwen MPS 训练、保存、目录解码与安装验证；最小训练用于验收流程 | [实施验收](docs/experiments/acceptance-20261222/report.md) |
| SID 初始化 | 独立正态在已有初始化配对实验中表现更好；loss 下降和候选分散程度不足以单独判断推荐效果 | [初始化对照](docs/experiments/new289-20261222/report.md) |
| 历史基线 | 4,533 条共同测试、三个 seed 的平均 HR@10 为 9.177%，同样本热门基线为 6.089%；平均 HR@1 尚未超过基线 | [完整测试](docs/experiments/unified-20261222/report.md) |
| 历史响应 | 固定模型的 32 条样本中，移除和打乱历史会改变预测；泛化与显著性仍需扩大验证 | [历史消融](docs/experiments/acceptance-20261222/history-ablation/report.md) |
| 标题辅助监督 | 固定推荐曝光后，“历史→下一商品标题”的 Top10 增量更一致；双向标题对齐的稳定收益尚未确认 | [两种预算对照](docs/experiments/alignment-20261224/report.md) |

小样本与完整测试分别解释；跨 seed 标准差不等于统计显著性。指标按完整 SID 计算，碰撞组内的不同商品不可区分。

## 快速运行

在项目根目录执行，已验证 Python 3.12.14：

```bash
python3.12 -m venv "$HOME/.cache/minionerec/mac-venv"
source "$HOME/.cache/minionerec/mac-venv/bin/activate"
python -m pip install -r requirements-mac.txt

minimaconerec doctor --device mps
minimaconerec prepare --config mac_smoke
minimaconerec train --config mac_smoke
minimaconerec evaluate --config mac_smoke
minimaconerec compare --config mac_smoke \
  --output-dir outputs/mac/smoke-comparison outputs/mac/smoke
```

默认配置只读取本机缓存的 `Qwen/Qwen2.5-0.5B`。首次准备模型、指定本地权重、完整测试和新实验输出目录见 [Mac 运行指南](docs/mac-running.md)。两步训练用于验收链路；效果比较使用固定完整测试集和多 seed。

发行包和推荐命令名为 `minimaconerec`，也可用 `python -m minimaconerec`。原 `minionerec` 命令、Python 模块和 `python mac.py` 保持兼容；已有虚拟环境与模型缓存路径继续使用。

## 项目结构与验证

- [项目结构](docs/project-structure.md)：源码职责、学习章节、实验归档与证据保存方式。
- [学习总览](docs/learning/README.md)：按核心问题阅读，查看结论、限制与下一步。
- [Mac 运行指南](docs/mac-running.md)：安装、训练、评估、SID 算法及 CI。
- [实验索引](docs/experiments/README.md)：保留的报告、聚合指标与来源。
- [早期学习记录](docs/minionerec-mac-learning.md)：保留 2026-12-22 的排查过程。

```bash
python -m pip install -e ".[train,dev,faiss]"
python -m pytest tests
python -m pytest sid_generation/tests
python -m build --wheel --outdir "$HOME/.cache/minimaconerec/wheels"
```

两组测试必须使用独立进程，避免本机 PyTorch 与 FAISS 的 OpenMP 冲突。Mac/MPS CI 需要在线的自托管 Apple Silicon runner；配置检查与真实硬件验收的区别见运行指南。

## 个人贡献

| 范围 | 本项目新增或修改的内容 |
|---|---|
| Mac 运行链路 | 可安装 Python 包、统一 CLI、CPU/MPS 设备选择、真实 Qwen2.5-0.5B 训练和解码 |
| 数据与监督 | 固定训练样本、数据指纹、共享提示词、监督位置检查、明确的 SID 编号和独立正态初始化 |
| 评估与实验 | 同样本热门基线、多 seed 复核、历史消融、标题辅助任务和两种训练预算对照 |
| 工程验收 | 应用和 SID 分进程测试、wheel 构建、GitHub CPU 与自托管 Mac/MPS 检查 |
| 学习与记录 | 按问题组织学习章节，保留失败实验、对照结果、结论边界与复现入口 |

详细范围及上游基准见 [个人修改说明](docs/my-changes.md)。重新建立历史后，提交记录从当前项目快照开始；提交作者表示快照与修改的维护者，继承代码的原创归属仍属于原作者。
