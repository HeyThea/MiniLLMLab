# v0.2.0 真实推荐实验迁移验收

在同一份 Industrial_and_Scientific 冻结数据上，迁移前后的 4,533 条测试记录均生成了完全相同的有序 Top‑10 SID 列表。两次独立训练的最终模型权重文件也逐字节一致。

## 固定输入与比较方法

旧入口使用提交 `6547c80` 的 `minionerec train/evaluate`，新入口使用安装在仓库外的 v0.2.0 wheel 的 `minillmlab run --recipe rec_sft_baseline --evaluate-test`。两个进程都从 `tiny_model(seed=42)` 生成的同一份随机单层 Qwen2 权重开始。环境为 Linux x86_64 CPU、Python 3.12、PyTorch 2.8.0+cpu、Transformers 4.57.1、单线程、FP32、eager。

两边均使用 `mac_baseline` 的数据、训练与解码参数。固定数据和模型 seed 为 42，训练 3,000 条、验证 128 条、测试 4,533 条，有效 batch 为 8，更新 375 次。训练任务包含历史到 SID、SID 与标题双向映射、历史到标题。采用 10 个 beam 和完整 SID 命中口径，热门基线使用全部 36,259 条原始训练交互。

| 核对项 | 结果 |
|---|---|
| 训练、验证编码和监督位置 | 两份 `supervision.json` 相同 |
| SID 初始化与训练预算 | SID 初始向量指纹和实际曝光统计相同 |
| 末步推理权重 | `model.safetensors` 的 SHA‑256 相同 |
| 逐样本核验 | 样本、历史、目标、候选排名与候选商品映射均相同 |
| 独立复算 | `compare` 接受两个目录，模型和热门基线的指标一致 |

| 内容 | SHA‑256 |
|---|---|
| 训练编码顺序 | `0b93cd97f98e486eb15cca18afbc0968e3b8c803457a079561dd891fde1c250e` |
| 验证编码顺序 | `f8e0fc3ca38967d859e8c4b1a46d9424678d1e9ec6f8c5650937d8e72c0b38a6` |
| 测试样本身份 | `f6470713cfc4046886e032314cbca9648c8c903840a6c624c585ce2bb3bb5270` |
| 末步模型权重 | `0282d6fdd835b8c365b173d4d3f19fff28f5f35e2d1bb895f4a0864173f26d50` |

该对照检验训练和评估协议的迁移一致性。预训练 Qwen 的正式效果见[标题对齐实验](../alignment-20261224/report.md)。

## Qwen2.5-0.5B 小规模运行

Intel Mac 上使用 Python 3.12、PyTorch 2.2.2、Transformers 4.57.1 和 CPU FP32。项目声明的 PyTorch 2.8 组合在上面的 Linux CPU 环境验收。

- `rec_sft_local` 从 24 条训练记录中实际曝光 4 条，完成 2 次更新。保存前后 8 条验证预测一致。用提交 `6547c80` 的评估器独立加载同一 checkpoint，4 条测试记录的 Top‑10 顺序、商品映射和指标与新入口逐条一致。该测试规模仅用于检查执行流程。
- 上述 4 条曝光都是标题相关任务。为覆盖主推荐任务，另用 `rec_sft_baseline` 加载 1,000 条冻结的 `history_to_sid` 记录，验证样本数设为 2，梯度累积设为 2，预热步数设为 0，执行 1 次更新。该次运行只使用训练集和验证集。

## 自动化检查

Linux CPU 上应用测试通过 167 项，另有 58 个子测试通过。15 项跳过，涉及 MPS、CUDA 和外部 API。独立 SID 测试通过 50 项及 59 个子测试。补充检查覆盖了测试文件缺失时的验证流程、YAML 的 Top‑3 配置、产物校验和被修改时的拒绝行为，以及仓库外 wheel 的安装和运行。

## 架构迁移后的复核

将训练引擎、设备和产物管理迁入 MiniLLMLab 后，在 Intel Mac CPU 上以 Python 3.12、PyTorch 2.2.2 和 Transformers 4.57.1 执行应用测试。169 项通过，另有 58 个子测试通过。20 项跳过，涉及 MPS、CUDA、可选 SID 依赖和外部 API。该环境的 PyTorch 版本低于项目声明的 2.8，前文 Linux 验收对应本轮架构调整前的代码。

在仓库外安装新 wheel 后，三个命令入口和内置配置均可用。使用 `verify` 校验先前的 375 步实验，再用 `compare` 对先前两份 4,533 条预测重算指标，结果相同。本轮未重新执行 375 步全量训练。

独立的 `evaluate-test` 读取架构调整前保存的 Qwen 小规模检查点，4 条测试预测文件与原结果逐字节一致。测试产物单独发布，关联训练清单指纹。

随后用相同的 Qwen2.5-0.5B 基础权重和 `rec_sft_local` 配置重新训练两步。对照目录为 `outputs/lab/v020-qwen-local` 和 `outputs/lab/v020-arch-qwen-local`。两个目录的 `supervision.json`、模型权重、8 条验证预测、4 条测试预测和 `metrics.json` 均逐字节一致。模型文件的 SHA‑256 为 `5012177d1e101f5d82e9294b338a68804e11bf8ca191dadf7ad230f0b1902a38`。

批量流程在仓库外使用已安装的 wheel 和与本机相同版本的训练依赖验证。A/B/C 三组都使用冻结训练数据和随机小模型，模型 seed 为 42、43，数据 seed 固定为 42。在测试进程中将每次训练缩为 1 次更新、8 条曝光，验证和测试各 4 条。6 次独立训练、6 次测试、3 组配对汇总均完成。第二次执行复用全部已校验的训练与评估结果，日志数量没有增加。正式 YAML 和默认预算保持不变。本次验证只检查运行与复用流程。

## 复核入口

[配方与命令](../../framework-quickstart.md#真实推荐实验) · [回归测试](../../../tests/test_recommendation_recipes.py) · [冻结样本](../../../data/baselines/Industrial_and_Scientific_1000_seed42/README.md)

本地原始产物位于 `outputs/lab/v020-legacy-tiny` 和 `outputs/lab/v020-migrated-tiny`。复算时指定新的输出目录。

```bash
minillmlab verify outputs/lab/v020-migrated-tiny
minillmlab compare outputs/lab/v020-legacy-tiny outputs/lab/v020-migrated-tiny --output-dir outputs/lab/parity-recheck
```
