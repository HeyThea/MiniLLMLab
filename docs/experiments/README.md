# 实验结果索引

本目录保留实验报告、聚合指标、CSV 和来源指纹。模型权重、完整逐样本预测、训练日志及临时脚本保存在本地 `outputs/`，不随仓库发布。

## 按问题查找证据

第一次阅读建议从 [学习总览](../learning/README.md) 开始；下表将核心问题对应到原始实验记录。

| 核心问题与阅读入口 | 实验依据 |
|---|---|
| [模型如何根据用户历史预测下一商品？](../learning/01-pipeline.md) | [工程实施验收](acceptance-20261222/report.md) |
| [为什么 loss 下降，推荐仍可能零命中？](../learning/02-sid.md) | [初始化配对](new289-20261222/report.md)、[统一对比](unified-20261222/report.md) |
| [模型是否超过热门推荐，历史是否影响预测？](../learning/03-evaluation.md) | [完整测试复核](acceptance-20261222/fulltest-final/report.md)、[历史消融](acceptance-20261222/history-ablation/report.md) |
| [标题辅助监督能否改善下一商品推荐？](../learning/04-title-alignment.md) | [两种预算对照](alignment-20261224/report.md) |

## 按实验批次追溯

| 结果组 | 范围 | 入口 |
|---|---|---|
| v0.3.0 开发验收 | Qwen2.5 全参数与 LoRA、SID 指定行训练、循环小模型及旧检查点重放 | [报告](adaptation-20261226/report.md) · [JSON](adaptation-20261226/results.json) |
| v0.2.0 推荐配方迁移 | 真实 Amazon 数据、随机小模型、375 次更新、4,533 条测试预测逐条核验 | [报告](rec-migration-20261226/report.md) |
| MiniLLMLab 基础框架 | 组件契约、文本/推荐共用 SFT、CPU/MPS 双任务验收、安装与实验发布 | [报告](framework-20261225/report.md) |
| 统一实验对比 | 22 条记录、12 次独立训练；明确区分 128 条和完整测试、复用权重与探索性重排 | [报告](unified-20261222/report.md) · [CSV](unified-20261222/comparison.csv) · [JSON](unified-20261222/comparison.json) |
| 新增 289 行正态初始化 | 相同 seed、数据、步数与 128 条测试的两组配对 | [报告](new289-20261222/report.md) · [CSV](new289-20261222/comparison.csv) · [JSON](new289-20261222/comparison.json) |
| 完整测试与三 seed | 4,533 条共同测试；历史训练和推理的结果 | [报告](multiseed-20261221/report.md) · [CSV](multiseed-20261221/comparison.csv) · [JSON](multiseed-20261221/comparison.json) |
| Mac 工程实施验收 | 真实 MPS 最小训练、安装、固定样本、解码、SID 与测试 | [报告](acceptance-20261222/report.md) · [清单](acceptance-20261222/acceptance.json) |
| 完整测试指标复核 | 复用历史预测，未重新训练或推理 | [报告](acceptance-20261222/fulltest-final/report.md) · [CSV](acceptance-20261222/fulltest-final/comparison.csv) · [JSON](acceptance-20261222/fulltest-final/comparison.json) |
| 历史响应消融 | 同 checkpoint、前 32 条测试，原历史 / 移除 / 打乱顺序 | [报告](acceptance-20261222/history-ablation/report.md) · [CSV](acceptance-20261222/history-ablation/comparison.csv) · [JSON](acceptance-20261222/history-ablation/comparison.json) |
| 标题对齐消融 | A/B/C × 三个 seed，4,533 条共同测试；并列比较固定更新次数与固定推荐曝光 | [报告](alignment-20261224/report.md) · [CSV](alignment-20261224/comparison.csv) · [JSON](alignment-20261224/results.json) |

指标以完整 SID 为单位，碰撞组内不同商品不可区分。小样本与完整测试的指标不能直接比较；跨 seed 样本标准差不等于置信区间，探索性处理仍需独立验证。

结构化文件中的 `outputs/...` 来源路径以工作区根目录为基准，只用于追溯本地原始产物。报告中的文件链接均指向随仓库保留的文件。迁移的原文件指纹和发布文件指纹见 [来源清单](provenance.json)；原始报告保留在本地，迁移没有重新运行实验。

复现实验见 [运行指南](../mac-running.md) 和 [固定样本包](../../data/baselines/Industrial_and_Scientific_1000_seed42/README.md)。

标题对齐的三组实验配置、预算口径、训练脚本与验收规则见 [实验设计](alignment-ablation-design.md)。两种预算的正式结果已完成，C 三个 seed 经一致性核验后跨预算复用。
