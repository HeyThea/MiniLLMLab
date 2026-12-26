# 固定基线样本包

类别：Industrial_and_Scientific；数据抽样 seed：42；原始训练记录：36,259 条。

| 任务组 | 条数 | 抽样规则 |
|---|---:|---|
| 历史 → 下一商品 SID | 1,000 | 258 条补齐 560 个目标 token，再随机补入 742 条不同记录 |
| SID 与标题对齐 | 1,000 | 标题 → SID 和 SID → 标题各 500 条；各方向覆盖抽样 |
| 历史 → 下一商品标题 | 1,000 | 与主推荐任务共用原始训练记录 |
| 合计 | 3,000 | 仅使用训练目标及已有静态商品目录 |

`manifest.json` 保存原始行号、抽样规则和文件 SHA256。`train.csv`、`item_alignment.jsonl`、两个商品目录 JSON 与 `token_coverage.csv` 保持冻结，准备流程会校验全部文件；修改其中任何一个文件都不能沿用这份基线。

`token_coverage.csv` 分别记录原始训练目标计数、抽样正标签计数和 SID → 标题的输入计数。输入计数不算正标签监督。冻结样本具有 560/560 的 SID 正标签覆盖，但训练未完成一轮时未必已见到全部 token。

在项目根目录安装后执行：

```bash
minionerec prepare --config mac_baseline
minionerec train --config mac_baseline
minionerec evaluate --config mac_baseline
```

正式配置固定 128 条验证数据，使用完整 4,533 条测试；有效 batch 为 8，375 次更新对应 3,000 条训练数据恰好一轮。验证和测试与训练独立，数据准备不会读取它们的目标来选择训练记录。配置见 [正式基线](../../../src/minillmlab/recommendation/configs/mac_baseline.yaml)，安装与输出目录规则见 [运行指南](../../../docs/mac-running.md)。

本目录从历史固定样本包迁移，6 个数据及清单文件逐字节保留；训练样本、SID 编号和初始化方案的对比见 [统一实验报告](../../../docs/experiments/unified-20261222/report.md)。
