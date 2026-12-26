# v0.3.0 开发验收 · 模型扩展与 LoRA

同一条 SFT 管线可以切换基础模型、参数适配和生成策略。Qwen2.5-0.5B 的 LoRA 实验保留了所有原始权重，只训练低秩矩阵与指定 SID 行。可训练参数占 0.2103%。本次预算用于校验框架，推荐质量仍需正式对照实验。

## 真实推荐数据对照

使用 Amazon Industrial and Scientific 的 `rec_sft_local` 配方。两次实验的代码指纹、原始权重、目录、SID 初始化、数据顺序、监督位置和曝光均已核对。模型与数据种子为 42，CPU FP32、eager、4 个线程，学习率 0.00002，有效 batch 2，更新 2 次。验证和显式测试均用 10 个 beam，按完整 SID 计分。[原始统计与文件指纹](results.json)保留在仓库。

| 指标 | 全参数 | LoRA + 指定 SID 行 |
|---|---:|---:|
| 总参数 | 494,534,528 | 495,576,960 |
| 可训练参数 | 494,534,528 | 1,042,432 |
| 训练耗时（秒） | 89.20 | 20.39 |
| 训练与验证结束后的进程 RSS（MiB） | 2,119.2 | 2,270.4 |
| 验证损失 | 9.5593 | 12.8219 |
| 验证 HR@10（8 条） | 0 | 0 |
| 测试 HR@10（4 条） | 0.25 | 0 |
| 测试 NDCG@10（4 条） | 0.1077 | 0 |

两组都从 24 条训练记录中实际看到 4 条，其中历史到标题 2 条、标题到 SID 和 SID 到标题各 1 条。4 条测试样本中相差 1 次命中就会让 HR@10 相差 0.25。不能从这些分数推断两种方法的优劣。计时是单次记录，机器还在执行其他验证，RSS 为采样时点值，无法推断峰值或稳定的加速比。

### 参数核对

1. 对比原始模型与适配器检查点中的基础权重。逐张量转换为相同精度后，290 个张量的原始区域完全相同，包含词表原有的 151,936 行。
2. 在 24 个物理层的 `q_proj` 和 `v_proj` 各注入一组 LoRA，秩为 8，alpha 为 16，dropout 为 0.05。共 540,672 个低秩参数，48 个初始为零的 B 矩阵训练后均有非零值。
3. 输入和输出共享权重，额外训练 560 × 896 = 501,760 个 SID 参数。对比扩表后的初始行与适配器中的有效行，560 行均发生变化。实际监督只有 3 个 SID 位置，行发生变化不能作为样本覆盖的依据。
4. 推理检查点保存未合并的完整基础权重和独立适配器。重载时无需原始模型目录。使用最终代码在独立进程运行 `evaluate-test`，4 条测试预测与原始 LoRA 结果逐字节一致。适配器权重约 4 MiB，完整检查点仍需保存一份基础模型。

### 单独验证下一商品预测

使用[主任务小规模配置](../../../configs/rec_lora_main_smoke.yaml)读取冻结的 1,000 条 `history_to_sid` 记录，只执行 1 次更新和 2 条验证。此项只读取训练与验证数据。实际曝光两条历史，监督覆盖 6 个 SID 位置、5 个不同 Token，监督文件与 v0.2.0 的同配置记录一致。验证损失为 15.0206，两条验证预测均在重载后复现。

这次使用了补齐配置继承和检查点校验后的源码。两组对照使用同一份较早的开发代码，分别记录了[源码指纹](results.json)。

## 兼容性与模型扩展

- 在 Intel Mac CPU 上从同一 Qwen2.5-0.5B 初始权重重新训练全参数模型。对比 v0.2.0 的 `v020-arch-qwen-local`，末步模型权重、监督文件、8 条验证预测、4 条测试预测及指标文件均逐字节一致。
- 在 Linux x86_64 CPU 上直接加载 v0.2.0 的 `v020-migrated-tiny` 推理检查点。独立评估的 4,533 条 Top-10 预测与历史文件逐字节一致，SHA-256 为 `53f55e13634a8c649aca0a0be7d6f8836b83eb945dc0f5a27176bb457eb42805`。此处重放了已训练的模型，未重新训练 375 步。
- [循环小模型测试](../../../tests/test_models.py)核对单层重复三次和同初值三层展开模型的前向输出与梯度总和。[组合测试](../../../tests/test_model_integration.py)覆盖文本、推荐、全参数、LoRA 和跨进程离线重载。循环模型固定深度，关闭 KV 缓存。可变深度和专属缓存留在后续推理实验中。
- 在仓库外安装 wheel，验证基础 CLI 无需导入 Torch。训练环境运行 LoRA 循环小模型和真实 Amazon 数据配合随机小模型的实验，独立 `evaluate-test` 复现原测试预测。

## 测试结果

Linux CPU 使用可写的独立项目副本，分进程执行以下两套测试。

| 命令 | 通过 | 跳过 | 通过的子测试 |
|---|---:|---:|---:|
| `python -m pytest tests` | 216 | 15 | 58 |
| `python -m pytest sid_generation/tests` | 50 | 0 | 59 |

跳过项为 5 个 MPS、7 个 CUDA 和 3 个需要外部 API 凭据的测试。SID 套件另有 3 条 SWIG 类型弃用警告。

## 复现

真实 Qwen 对照使用 Intel Mac、Python 3.12、PyTorch 2.2.2。此版本低于项目训练依赖范围。Linux CPU 环境使用声明的 PyTorch 2.8.0+cpu。两者均使用 Transformers 4.57.1、PEFT 0.17.1。开发中保留了包版本 0.2.0，源码指纹见各次实验清单。

按[运行指南](../../framework-quickstart.md)安装依赖并缓存 Qwen2.5-0.5B。若权重位于独立目录，给下面三条命令分别添加 `--model /path/to/model`。每次复现实验使用新目录。

```bash
minillmlab run --recipe rec_sft_local --device cpu --adaptation full --evaluate-test --output-dir outputs/lab/v030-qwen-full
minillmlab run --recipe rec_sft_local --device cpu --adaptation lora --evaluate-test --output-dir outputs/lab/v030-qwen-lora
minillmlab run --recipe rec_sft_baseline --device cpu --config configs/rec_lora_main_smoke.yaml --output-dir outputs/lab/v030-qwen-lora-main
```

完整质量评估仍需预先固定多组种子与正式训练预算，使用验证集确定配置后再运行测试。MPS 和 CUDA 的新组合尚待真机验收。
