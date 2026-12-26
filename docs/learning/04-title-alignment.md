# 4. 标题辅助监督能否改善下一商品推荐？

[学习总览](README.md) · 上一章：[模型是否超过热门推荐，历史是否影响预测？](03-evaluation.md)

## 问题与初始判断

我希望检验标题辅助监督能否改善下一商品推荐，并分别识别双向 SID/标题对齐和“历史→下一商品标题”的增量。

固定更新次数的初始实验显示 Top10 改善，但不同组的推荐任务曝光量不同。因此补充固定推荐曝光的实验，检查收益是否仍然保留。

## 代码机制与最小验证

| 任务 | 输入 | 回答目标 |
|---|---|---|
| `history_to_sid` | 用户的时序商品 SID 历史 | 下一商品完整 SID |
| `sid_to_title` | 商品完整 SID | 商品标题 |
| `title_to_sid` | 商品标题 | 商品完整 SID |
| `history_to_title` | 用户的时序商品 SID 历史 | 下一商品标题 |

任务提示词与监督位置见 [prompts.py](../../src/minillmlab/recommendation/prompts.py)。[prepare.py](../../src/minillmlab/recommendation/prepare.py) 根据 `data.tasks` 真正移除未选任务，所有保留任务的 loss 权重均为 1。

[训练引擎](../../src/minillmlab/training/engine.py) 记录各任务的实际样本曝光、监督 token、SID 正标签和输入 token。输入量排除 padding，监督量排除提示词。

[批量消融模块](../../src/minillmlab/recommendation/alignment.py) 核对共享记录、基础模型、同 seed 初始 SID embedding、实际训练预算、checkpoint 指纹和完整预测协议。[对齐实验测试](../../tests/test_alignment_ablation.py) 包含真实冻结数据准备、小模型参数更新，以及错误 checkpoint 或不完整测试的拒绝。

## 对照实验

| 组别 | 训练任务 | 训练记录数 | 配置 |
|---|---|---:|---|
| A | 历史→下一商品 SID | 1,000 | [A 配置](../../configs/alignment_a_main.yaml) |
| B | A＋SID→标题、标题→SID，各 500 条 | 2,000 | [B 配置](../../configs/alignment_b_bidirectional.yaml) |
| C | B＋历史→下一商品标题，1,000 条 | 3,000 | [C 配置](../../configs/alignment_c_history_title.yaml) |

三组共用相同的主推荐记录，B/C 共用相同的双向标题记录。C 的历史→标题复用 A 的交互，没有新增独立用户行为；标题方向各 500 条也不表示同一批 500 个商品都翻译两个方向。

共同设置为 Qwen2.5-0.5B、固定商品 SID、数据 seed 42、模型 seed 42/43/44、有效 batch 8、完整 4,533 条共同测试。末步 checkpoint 固定，未依据测试结果选择步数。

| 预算 | A/B/C 更新次数 | A/B/C 推荐任务实际曝光 | 回答的问题 |
|---|---|---|---|
| `matched_steps` | 375 / 375 / 375 | 3,000 / 1,494 / 1,000 | 固定更新次数，用辅助任务替换部分推荐训练是否有益？ |
| `matched_main` | 125 / 250 / 375 | 1,000 / 1,000 / 1,000 | 固定推荐曝光，再添加辅助监督是否有益？ |

补充实验各组训练自己的数据一轮。固定更新次数不保证文本 token 数和时间相同，固定推荐曝光也不保证更新次数和线性学习率轨迹相同。

`matched_steps` 九次训练与评估完成，`matched_main` 的 A/B 六次重新训练与评估完成。C 三个结果经配置、源码、环境、权重和预测一致性核验后复用；两种预算的 18 个结果条目对应 15 次独立训练。

## 实验结果

三个 seed 的均值±样本标准差。下表三项指标均按百分制，箭头为 `matched_steps → matched_main`：

| 组别 | HR@1 | HR@10 | NDCG@10 |
|---|---:|---:|---:|
| A | 4.339±0.160 → 4.419±0.127 | 7.648±0.313 → 9.089±0.440 | 5.809±0.190 → 6.564±0.089 |
| B | 4.500±0.175 → 4.449±0.180 | 9.140±0.464 → 9.354±1.376 | 6.570±0.268 → 6.612±0.577 |
| C | 4.419±0.205 → 4.419±0.205 | 10.045±0.973 → 10.045±0.973 | 6.872±0.433 → 6.872±0.433 |

同 seed 先算差值再求均值，单位为百分点。最后一列为补充实验的 HR@10 正向 seed 数：

| 对比 | HR@1：原→补充 | HR@10：原→补充 | NDCG@10：原→补充 | 正向 seed |
|---|---:|---:|---:|---:|
| B − A | +0.162 → +0.029 | +1.493 → +0.265 | +0.761 → +0.049 | 1/3 |
| C − B | −0.081 → −0.029 | +0.904 → +0.691 | +0.302 → +0.260 | 3/3 |
| C − A | +0.081 → 0.000 | +2.397 → +0.956 | +1.063 → +0.309 | 2/3 |

完整指标、实际预算与来源见 [正式报告](../experiments/alignment-20261224/report.md) 和 [结果 JSON](../experiments/alignment-20261224/results.json)。

## 结论与边界

1. 双向标题对齐的收益在固定推荐曝光后明显缩小，HR@10 仅 1/3 个 seed 为正，稳定收益尚未确认。
2. “历史→下一商品标题”的 Top10 增量更一致，两种预算中 C−B 的 HR@10 均为三个 seed 全部正向。但补充实验 NDCG@10 仅 2/3 正向，HR@1 两次下降、一次持平。
3. C 的 Top10 均值最高，固定推荐曝光后相对 A 的优势缩小，HR@10 仅 2/3 个 seed 为正。
4. A 的 HR@10 随 375→125 次更新从 7.648% 变为 9.089%，说明基线配置会影响收益判断；是否由过拟合导致尚未验证。

两种预算尚未完全匹配计算量和学习率轨迹，三个 seed 不足以认定统计显著性。推荐收益也没有直接证明标题语义对齐机制；标题重名和完整 SID 碰撞仍需分别考虑。

我学到的是先明确实验在回答“替换部分推荐训练”还是“追加辅助训练”，然后依据真实曝光和逐 seed 方向解释增益。

## 复现与来源

先按 [运行指南](../mac-running.md) 安装训练依赖并准备模型缓存。在项目根目录查看预算，不创建产物：

```bash
bash scripts/train_alignment_ablation.sh --budget matched_steps --dry-run
bash scripts/train_alignment_ablation.sh --budget matched_main --dry-run
```

使用新的输出根运行两种预算，默认各三个 seed：

```bash
bash scripts/train_alignment_ablation.sh \
  --budget matched_steps --output-root outputs/mac/learning/alignment
bash scripts/train_alignment_ablation.sh \
  --budget matched_main --output-root outputs/mac/learning/alignment
```

脚本使用 `${PYTHON:-python}`，可指定已安装依赖的解释器。`--stage prepare` 只准备并核对数据；`train/evaluate/compare` 可分阶段执行。默认脚本会分别生成两种预算的 C，本次已发布结果则复用了经核验的 C，应在核对训练次数时区分。

来源：[详细设计与命令](../experiments/alignment-ablation-design.md) · [正式报告](../experiments/alignment-20261224/report.md) · [聚合 CSV](../experiments/alignment-20261224/comparison.csv) · [逐 seed 结果与来源指纹](../experiments/alignment-20261224/results.json)。

## 自检

1. 为什么 A/B/C 同为 375 次更新，推荐任务的实际曝光仍不同？
2. `matched_main` 固定了什么，又有哪些预算没有固定？
3. 为什么 B−A 与 C−B 要按相同 seed 配对？
4. 为什么两种预算的 C 不能算六次独立重复训练？
5. C−B 的 HR@10 三个 seed 都为正，为什么仍不能宣称统计显著或证明语义机制？
