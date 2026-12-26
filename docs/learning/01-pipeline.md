# 1. 模型如何根据用户历史预测下一商品？

[学习总览](README.md) · 下一章：[为什么 loss 下降，推荐仍可能零命中？](02-sid.md)

## 问题与初始判断

生成式推荐将“选择下一商品”转化为“生成下一商品的 SID”。例如，用户历史为 `[商品 A 的 SID, 商品 B 的 SID]`，训练目标为商品 C 的完整 SID。

我先验证数据、标签和解码是否正确，再讨论推荐效果。训练完成、loss 有限和候选合法分别证明链路的不同部分，还需要命中指标判断是否选对商品。

## 代码机制与最小验证

```mermaid
flowchart LR
    A["时序交互与商品目录"] --> B["固定样本与任务编码"]
    B --> C["回答位置的监督微调"]
    C --> D["目录约束生成完整 SID"]
    D --> E["同样本指标与基线"]
```

| 环节 | 实现 | 需要核对的内容 |
|---|---|---|
| 数据准备 | [prepare.py](../../src/minillmlab/recommendation/prepare.py) | 训练来源、时序历史、目标、固定样本与指纹 |
| 提示词与标签 | [prompts.py](../../src/minillmlab/recommendation/prompts.py) | 训练和推理共用提示词，回答完整保留 |
| 参数更新 | [sft.py](../../src/minillmlab/sft.py) | 实际更新、样本曝光、监督 token 与 checkpoint |
| 目录与解码 | [catalog.py](../../src/minillmlab/recommendation/catalog.py)、[evaluation.py](../../src/minillmlab/recommendation/evaluation.py) | 前缀约束、合法且不重复的完整 SID |
| 指标复核 | [metrics.py](../../src/minillmlab/recommendation/metrics.py) | 样本身份、真实目标、候选名次与分母 |

一条训练记录由提示词和回答拼接组成。下面是编码位置的示意，数字为示例 token ID：

| 张量 | 提示词 1 | 提示词 2 | SID 第 1 段 | SID 第 2 段 | SID 第 3 段 | 换行 | EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| `input_ids` | 11 | 12 | 41 | 42 | 43 | 44 | 2 |
| `attention_mask` | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| `labels` | -100 | -100 | 41 | 42 | 43 | 44 | 2 |

`input_ids`、`attention_mask`、`labels` 在一个 batch 中均为 `[batch_size, sequence_length]`。模型输出 `logits` 的形状为 `[batch_size, sequence_length, vocabulary_size]`。

`labels=-100` 表示该位置不参与损失；提示词仍是预测的输入。因果语言模型在内部将预测和标签错开一个位置：上表提示词 2 位置的输出预测 SID 第 1 段，SID 第 1 段位置的输出预测第 2 段。因果注意力阻止预测读取未来 token。

`attention_mask` 区分真实 token 与 padding，不承担选择监督位置的职责。左侧 padding 的 mask 为 0、标签为 -100。`encode_record` 在长度不足时截断提示词前部，保留完整回答和前置上下文；回答包含 SID、换行和 EOS。

最小验证见 [应用测试](../../tests/test_mac.py)：`test_labels_preserve_target_and_mask_only_context` 检查标签与截断，`test_prompt_shared_between_training_and_inference` 检查提示词，`test_prefix_catalog_uses_actual_sequence_length_and_records_collisions` 检查目录长度与碰撞。

## 对照实验

工程验收使用 `mac_smoke`：每个任务组 8 条、合计 24 条训练记录，验证 8 条、测试 4 条，micro batch 1、梯度累积 2、两次参数更新。

验收包含工作区运行和干净 wheel 安装后的运行，核对实际设备、更新数、样本曝光、有限损失、checkpoint 和合法预测。另用真实 tokenizer 与小型模型检查三段、四段混合 SID 的解码长度。

普通训练与带权训练分别验收。带权损失的归一化不同，其 loss 数值不用于直接比较推荐效果。

## 实验结果

2026-12-22 的 [实施验收](../experiments/acceptance-20261222/report.md) 记录：

| 验收 | 实测结果 |
|---|---|
| 工作区最小训练 | MPS，两次更新、4 条样本曝光，验证损失 8.448568 |
| wheel 安装后训练 | 两次更新、4 条样本曝光，验证损失 8.448570 |
| 监督一致性 | 正式基线的 3,000 条训练、128 条验证编码逐 token 核对一致 |
| 目录解码 | 动态 SID 长度、合法候选和碰撞记录通过验证 |
| 最小训练推荐指标 | 模型与同样本热门基线的 HR@1、HR@10、NDCG@10 均为 0 |

这些是当次历史验收结果。本章没有重新训练模型；数值、环境和安装指纹可在原报告及 JSON 中核对。

## 结论与边界

数据准备、回答监督、参数更新、保存和目录解码的主链路已通过验证。两步训练的零命中说明这次最小训练没有选对目标商品，效果判断需要更充分的训练和完整测试。

我学到的是将实现正确性与推荐质量分别验收。候选都合法只证明遵守目录，回答格式正确也不能替代完整 SID 的命中。

本地真实 Qwen 训练验收为 Apple Silicon MPS、float32、eager attention。CPU 的基础验证和前向比较不代表 CUDA 专属优化已经验收。

## 复现与来源

先按 [运行指南](../mac-running.md) 安装依赖并准备基础模型缓存，然后在项目根目录执行。下列输出目录应为新的实验目录：

```bash
learning_run="$PWD/outputs/mac/learning/pipeline"
python -m minionerec doctor --device mps
python -m minionerec prepare --config mac_smoke --output-dir "$learning_run"
python -m minionerec train --config mac_smoke --output-dir "$learning_run"
python -m minionerec evaluate --config mac_smoke --output-dir "$learning_run"
python -m minionerec compare --config mac_smoke \
  --output-dir "${learning_run}-comparison" "$learning_run"
```

来源：[实施验收报告](../experiments/acceptance-20261222/report.md) · [监督与数据协议](../experiments/acceptance-20261222/data_protocol.json) · [安装验收](../experiments/acceptance-20261222/installation_acceptance.json) · [混合长度解码](../experiments/acceptance-20261222/decode_lengths.json)。

## 自检

1. 提示词的 `labels=-100`，为什么它仍能影响预测？
2. 第一个 SID token 由哪个位置的输出预测？因果注意力如何避免读取答案？
3. 候选都合法而 HR@10 为 0，分别说明什么？
4. 为什么 padding mask 与监督掩码不能互相替代？
