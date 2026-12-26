# 3. 模型是否超过热门推荐，历史是否影响预测？

[学习总览](README.md) · 上一章：[为什么 loss 下降，推荐仍可能零命中？](02-sid.md) · 下一章：[标题辅助监督能否改善下一商品推荐？](04-title-alignment.md)

## 问题与初始判断

我希望回答两个问题：模型的推荐效果是否超过简单热门推荐，以及用户历史是否真的影响模型输出。

小测试中的提升、候选多样性和更低 loss 都不能独立回答这些问题。效果比较需要共同测试样本；历史响应需要固定模型并主动改变输入。

## 代码机制与最小验证

本项目每条测试样本只有一个真实下一商品，指标按完整 SID 精确匹配：

```text
HR@10 = 真实完整 SID 出现在前 10 名的样本数 ÷ 全部测试样本数

每条样本的 NDCG@10 贡献：
  真实完整 SID 在前 10 名：1 ÷ log2(真实目标名次 + 1)
  未命中：0
NDCG@10 = 全部样本贡献之和 ÷ 全部测试样本数
```

例如，128 条样本中只有一条命中且排第 6，HR@10 为 `1/128=0.78125%`，NDCG@10 为 `1/log2(7)/128≈0.002783`。分母始终包含未命中的样本。

[metrics.py](../../src/minillmlab/recommendation/metrics.py) 独立重算指标；[evaluation.py](../../src/minillmlab/recommendation/evaluation.py) 核对预测、样本与协议；[compare.py](../../src/minillmlab/recommendation/compare.py) 负责对比和历史消融。

对比前需要核对相同的样本身份与顺序、历史、目标、SID 目录、提示词、候选数和过滤规则。热门基线统计原始训练集的目标频次，为所有共同测试样本提供相同的热门 Top10。

[应用测试](../../tests/test_mac.py) 检查第 6 名的完整指标公式、不同样本或目标的拒绝、预测篡改的拒绝，以及提示词协议不一致的拒绝。

## 对照实验

| 实验 | 固定项 | 改变项 | 回答的问题 |
|---|---|---|---|
| 模型与热门基线 | 同一批 4,533 条测试、目标与指标单位 | 候选排序来源 | 模型是否超过简单热门推荐？ |
| 三个模型 seed | 训练数据、模型配置与共同测试 | 模型随机 seed 42/43/44 | 结果对模型随机性的波动有多大？ |
| 历史响应消融 | 同一 checkpoint、同 32 条样本和下一商品目标 | 原历史、移除历史、打乱历史 | 历史内容与顺序是否影响输出？ |
| 扩大测试范围 | 同一 checkpoint | 前 128 条与完整 4,533 条测试 | 小测试目标分布是否影响观察？ |

历史消融中，`original` 保留历史，`removed` 清空历史，`permuted` 打乱顺序。目标商品保持一致，并统计首位预测与 Top10 候选集合变化数。

以下完整测试是历史基线的结果，已发布预测协议为 `legacy_eval` 提示词、`cutoff_len: null`。32 条历史消融与第 4 章标题对齐使用 `shared` 提示词。各批次应分别核对配置、协议与来源。

## 实验结果

历史基线为覆盖优先 3,000 条、560 行全部新建、独立正态初始化、375 次更新。HR 指标为百分制，NDCG 为原始值。

| 完整测试 4,533 条 | HR@1 | HR@10 | NDCG@10 |
|---|---:|---:|---:|
| seed 42 | 4.21% | 10.28% | 0.069022 |
| seed 43 | 3.88% | 8.47% | 0.058997 |
| seed 44 | 4.63% | 8.78% | 0.065154 |
| 三 seed 均值 | 4.243% | 9.177% | 0.064391 |
| 同样本热门基线 | 4.412% | 6.089% | 0.050056 |

HR@10 的跨 seed 样本标准差为 0.968 个百分点，NDCG@10 为 0.005056。三个 seed 的 HR@10 和 NDCG@10 均超过热门基线，平均 HR@1 尚未超过。

固定模型、前 32 条测试的历史消融：

| 输入历史 | HR@1 | HR@10 | NDCG@10 | 首位变化样本 | Top10 集合变化样本 |
|---|---:|---:|---:|---:|---:|
| 原历史 | 6.25% | 15.625% | 0.107700 | 0 | 0 |
| 移除历史 | 0 | 0 | 0 | 32 | 32 |
| 打乱顺序 | 6.25% | 9.375% | 0.078125 | 15 | 29 |

变化数相对原历史计算。移除历史的目标仍相同，变化来自输入干预。

同一热门基线在前 128 条测试的 HR@10 为 15.625%，完整测试为 6.089%。这说明测试范围与目标分布会影响指标，不能把扩大测试后的数值变化直接解释为模型退化。

## 结论与边界

历史基线的 Top10 提升通过完整测试和三个模型 seed 复核，首位推荐的稳定提升尚未确认。三 seed 标准差表示模型随机性的波动，不是置信区间，也不等于统计显著性。

32 条历史干预支持模型对历史内容和顺序有响应。前缀小样本不足以说明整体人群的泛化效果；移除输入还会改变输入分布，后续应扩大样本并处理用户内相关性。

目录有 3,686 个商品、3,670 个唯一完整 SID，15 个碰撞组。SID 命中无法区分同一完整 SID 对应的不同商品。

已有热门重排和跨 seed 融合是探索性处理，复用了测试数据，应通过独立验证后再下效果结论。完整测试重评复用历史 checkpoint，重评条目不代表新增独立训练。

我学到的是同时观察命中、名次、热门集中度与历史响应，并把每种观察限制在实际验证过的范围内。

## 复现与来源

安装与新输出目录规则见 [运行指南](../mac-running.md)。从项目根目录核对指标机制：

```bash
python -m pytest tests/test_mac.py \
  -k "metrics_zero or paired_metrics or prediction_verification or compare_rejects"
```

若已取得同协议的三个运行目录，可用 `compare` 重算；程序读取并核对各目录的预测协议。直接重跑当前默认 `mac_baseline` 会产生 `shared` 协议的新实验，不等于上述历史数值的精确复现。

```bash
python -m minionerec compare --config mac_baseline \
  --output-dir outputs/mac/learning/full-comparison \
  /path/to/run-seed42 /path/to/run-seed43 /path/to/run-seed44
```

固定同一个 checkpoint 运行历史干预；以下路径需替换为自己的 checkpoint：

```bash
python -m minionerec history-ablation --config mac_baseline \
  --checkpoint /path/to/final_checkpoint \
  --test-samples 32 --output-dir outputs/mac/learning/history-ablation
```

来源：[统一实验报告](../experiments/unified-20261222/report.md) · [完整测试复核](../experiments/acceptance-20261222/fulltest-final/report.md) · [历史消融](../experiments/acceptance-20261222/history-ablation/report.md) · [历史消融结构化结果](../experiments/acceptance-20261222/history-ablation/comparison.json)。

## 自检

1. HR@10 和 NDCG@10 的分母是否包含未命中样本？
2. 为什么同一模型在 128 条和 4,533 条测试上的指标不能直接作为训练效果对照？
3. 移除历史后预测改变，是否足以证明历史提高了整体推荐效果？
4. 同一 checkpoint 的重新评估为什么不算一次独立训练？
