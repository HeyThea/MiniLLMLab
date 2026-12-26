# SID 与标题对齐：三组对比实验

目标：在相同的 Qwen 基础权重、商品 SID 和原始训练交互上，分别检验双向标题对齐与“历史 → 下一商品标题”的作用。两种预算的正式实验已完成，结果和结论见 [对比报告](alignment-20261224/report.md)。

## 三组配置

| 组别 | 历史 → 下一商品 SID | SID → 标题 | 标题 → SID | 历史 → 下一商品标题 | 数据集总行数 | 配置 |
|---|---:|---:|---:|---:|---:|---|
| A：仅推荐 | 1,000 | 0 | 0 | 0 | 1,000 | [alignment_a_main.yaml](../../configs/alignment_a_main.yaml) |
| B：加双向标题对齐 | 1,000 | 500 | 500 | 0 | 2,000 | [alignment_b_bidirectional.yaml](../../configs/alignment_b_bidirectional.yaml) |
| C：再加历史 → 标题 | 1,000 | 500 | 500 | 1,000 | 3,000 | [alignment_c_history_title.yaml](../../configs/alignment_c_history_title.yaml) |

三份配置继承 [mac_baseline](../../src/minillmlab/recommendation/configs/mac_baseline.yaml)，只通过 `data.tasks` 选择任务。数据准备会从训练文件中真正移除未选择的任务，不通过把 loss 权重设为零模拟移除。

A、B、C 的 1,000 条主推荐记录完全相同。B、C 的双向标题记录也完全相同，各方向 500 条来自已有冻结包，并非把 500 个商品全部翻译两个方向。C 的历史 → 标题任务复用主推荐任务的 1,000 条交互，没有新增 1,000 条独立用户行为。

## 固定项

| 项目 | 三组共同配置 |
|---|---|
| 基础模型 | `Qwen/Qwen2.5-0.5B`，读取同一份本地缓存；不接历史微调 checkpoint |
| 更新参数 | 全部模型参数，包括新增 SID embedding；不使用 LoRA 或 RL |
| SID | 复用 `Industrial_and_Scientific.index.json`；不重新训练量化器 |
| SID 文件 SHA256 | `53f1aefbe8b8aa774326c122606c6525300c5a325e7b78817739d465aeb335f8` |
| 冻结样本包 | `data/baselines/Industrial_and_Scientific_1000_seed42` |
| 数据 seed | 固定 `42`，所有模型 seed 使用同一份训练／验证／测试数据 |
| 模型 seed | `42 / 43 / 44`，每个 seed 分别训练 A、B、C；主实验共 9 次训练 |
| SID 初始化 | `all_new`；新增 560 行；独立正态分布，标准差 `0.02` |
| 默认设备 | Mac MPS；`float32`、`eager` attention、4 CPU threads |
| 单次微批 / 梯度累积 | `1 / 8`，每次更新使用 8 条记录，单设备运行 |
| 优化器 / 学习率 | `AdamW` / `0.00002`，线性学习率调度，20 次 warmup |
| 任务 / SID loss 权重 | 全部为 `1`；只对回答部分监督 |
| 序列长度 / checkpointing | `cutoff_len: 256` / 开启 gradient checkpointing |
| 验证集 | 固定 128 条，仅主推荐任务 |
| 测试集 | 完整 4,533 条，仅评估下一商品 SID |
| 解码 | 相同目录约束；beam 数 10；返回 10 个不同且合法的 SID |
| 输入历史 | `original`，相同 `shared` prompt |
| checkpoint 选择 | 固定最后一次更新；验证／测试结果不用于选择训练步数 |

同一模型 seed 的三组从相同基础权重及相同 SID 初始向量开始。训练数据集大小不同，打乱后的顺序会不同；模型 seed 的重复同时包含初始化和训练顺序的波动。MPS 不保证逐 bit 确定性。

## 两种预算口径

主实验使用 `matched_steps`：

| 组别 | 更新次数 | 累计样本曝光 | 名义数据轮数 | 主推荐任务曝光 |
|---|---:|---:|---:|---|
| A | 375 | 3,000 | 3 | 3,000 |
| B | 375 | 3,000 | 1.5 | 约 1,500，按实际记录统计 |
| C | 375 | 3,000 | 1 | 1,000 |

这里“样本曝光”指一条训练记录被用于一次前向／反向计算，重复读取也计数。更新次数与总记录曝光相同，但文本任务的输出长度不同，因此监督 token 数、输入 token 数和运行时间并不相同。B 在半轮处停止，不能把各任务的名义比例当作精确曝光次数。

主实验回答的是：**在相同更新次数与总记录曝光下，把一部分推荐训练替换为辅助任务是否有益。**

补充实验使用 `matched_main`，三组都恰好训练自己的数据集一轮：

| 组别 | 更新次数 | 累计样本曝光 | 主推荐任务曝光 | SID → 标题曝光 | 标题 → SID曝光 | 历史 → 标题曝光 |
|---|---:|---:|---:|---:|---:|---:|
| A | 125 | 1,000 | 1,000 | 0 | 0 | 0 |
| B | 250 | 2,000 | 1,000 | 500 | 500 | 0 |
| C | 375 | 3,000 | 1,000 | 500 | 500 | 1,000 |

补充实验回答的是：**推荐任务的曝光量相同，再添加辅助监督是否有益。** 它的更新次数和计算预算不同，应与主实验并列解释。两种预算模式保持同一个学习率调度规则，但补充模式的总更新数不同，学习率轨迹也不同。C 在两种模式中的配置相同，脚本为便于独立审计仍分别存放。

两种模式都不是严格的 token 预算匹配。只有三组当前的记录比例和统一 loss 设置，不能同时保证推荐曝光、更新次数、文本 token 数与时间全部相等。

## 运行脚本

批量入口为 `minillmlab alignment-ablation`。旧 Bash 和 Python 脚本转发到同一实现。安装 wheel 后在仓库外执行时，用 `--workspace` 指向包含 `configs/` 和 `data/` 的仓库。使用已安装本项目训练依赖的 Python 环境。默认模型已缓存时，全流程不会下载权重。按 [Mac 运行指南](../mac-running.md) 安装和激活环境后，在项目根目录执行：

```bash
# 查看三组 × 三个 seed 的预算和命令，不生成文件。
minillmlab alignment-ablation --dry-run

# 准备真实冻结数据，核对三组共享记录、SID、验证和测试身份；不训练模型。
minillmlab alignment-ablation --stage prepare

# 主实验：9 次独立训练 → 完整测试 → 汇总对比。
minillmlab alignment-ablation --budget matched_steps

# 补充实验：同样 9 次训练，但主推荐任务都曝光 1,000 次。
minillmlab alignment-ablation --budget matched_main
```

脚本使用 `${PYTHON:-python}`。例如不激活虚拟环境时：

```bash
PYTHON="$HOME/.cache/minionerec/mac-venv/bin/python" \
  bash scripts/train_alignment_ablation.sh --stage prepare --seeds 42
```

可分阶段运行；相同输出根、预算模式与 seed 列表必须保持一致：

```bash
bash scripts/train_alignment_ablation.sh --stage train --seeds 42
bash scripts/train_alignment_ablation.sh --stage evaluate --seeds 42
bash scripts/train_alignment_ablation.sh --stage compare --seeds 42
```

单 seed 只适合检查流程或获得初步结果，不能据此报告三个 seed 的波动。默认完整测试和每次 375 次更新仍然保留。

指定同一个本地模型或设备、独立输出目录：

```bash
bash scripts/train_alignment_ablation.sh \
  --model /absolute/path/to/base-model \
  --device cpu \
  --output-root outputs/mac/alignment-cpu \
  --seeds 42 43 44
```

CPU/MPS 均使用 float32。脚本按顺序启动独立训练和评估进程，每个进程退出后释放模型内存。每次执行会保留完整 stdout/stderr 日志。重跑会核对并复用已完成的训练和预测；失败且留下 checkpoint 的任务需要选择新的输出根，脚本不会删除已有产物。修改配置、脚本或 seed 列表后也应使用新的输出根。

三份 YAML 也可直接调用原有 CLI。单独运行一组时，使用独立输出目录：

```bash
alignment_output="$PWD/outputs/mac/alignment-single/a_main"
minimaconerec prepare --config configs/alignment_a_main.yaml --output-dir "$alignment_output"
minimaconerec train --config configs/alignment_a_main.yaml --output-dir "$alignment_output"
minimaconerec evaluate --config configs/alignment_a_main.yaml --output-dir "$alignment_output"
```

## 输出与验收

默认路径：

```text
outputs/mac/alignment-ablation/
  matched_steps/
    experiment_plan.json
    a_main/seed42/
      config.yaml
      prepared/
      train-*.log
      experiment/
        experiment.json
        training.json
        supervision.json
        checkpoint/
        validation_predictions.jsonl
      evaluate-*.log
      test/
        experiment.json
        test_predictions.jsonl
        evaluation_manifest.json
    b_bidirectional/seed42/...
    c_history_title/seed42/...
    comparison/
      report.md
      comparison.csv
      comparison.json
  matched_main/...
```

`ExperimentGroup` 将配置和数据审计结果写入 `experiment_plan.json`。每个任务的 `experiment/` 来自 `run --recipe rec_sft_baseline`。`training.json` 保存 SID 初始化和实际曝光、监督 token、SID 正标签与输入 token 统计。输入量排除 padding，监督量排除 prompt。

`evaluate-test` 校验训练产物后将测试结果独立发布到 `test/`，记录训练清单指纹。可分别用 `minillmlab verify` 核对两个目录。重复运行先校验再复用，已有旧版 `training_manifest.json`、`final_checkpoint/` 和 `predictions.jsonl` 的实验仍可用原格式汇总。

汇总前脚本会要求：

1. 三组共享任务的完整记录一致，SID、验证集和测试集一致；
2. 各组实际更新次数、记录曝光与对应预算一致；
3. 同一 seed 的 SID 初始 embedding 一致，所有训练的基础权重、源码与依赖版本一致；
4. 评估的 checkpoint 指纹与训练产物一致；
5. 预测覆盖完整测试，逐样本身份、历史、目标和解码口径一致。

报告在同一张表里给出 A、B、C 的 HR@1、HR@10、NDCG@10 均值和模型 seed 样本标准差，同时列出实际预算与训练时间。只在同一组内跨 seed 汇总，不把不同方案混合求均值。

重点查看同 seed 的 `B − A`（双向标题对齐）、`C − B`（历史 → 标题）及 `C − A` 差值。`comparison.json` 保存逐 seed 结果和配对差值。三个 seed 的标准差不是置信区间；逐 seed 的正态近似区间仅作诊断，不能代替处理用户内相关性的显著性检验。

预生成索引有 3,686 个商品、3,670 个唯一完整 SID，指标无法区分具有相同完整 SID 的商品。三组使用同一索引，因此碰撞口径一致。标题也可能重名，标题 → SID 并不天然一一对应；本轮沿用冻结映射，不改变标题去重或 SID 编号。

## 验证与正式结果

2026-12-23：完整应用测试 `124 passed, 3 skipped`。已实际执行主模式的三组数据准备，以及补充模式的三组 × 三个 seed 数据准备；共享记录和来源指纹核验通过。另使用本地小型 Qwen 架构模型完成三组各一次真实参数更新，验证任务移除、实际曝光统计和相同初始 SID embedding。

汇总流程用测试夹具验证按组跨 seed 汇总和配对差值，并验证其拒绝 checkpoint 或完整测试覆盖不匹配。夹具指标不属于正式效果结果。

2026-12-24：`matched_steps` 九次训练和完整评估完成；`matched_main` 的 A/B 六次重新训练和完整评估完成，C 三个结果在配置、源码、环境、基础权重、checkpoint 和预测一致性核验后复用。补充实验九组的推荐任务实际曝光均为 1,000，每组覆盖相同的 4,533 条测试样本。

两种预算可用上述命令独立复现，脚本会分别保存 C 的产物。本次报告中的 C 为跨预算共享的三个结果，不能视为额外的独立重复实验。完整指标、逐 seed 差值与原始产物指纹见 [结果 JSON](alignment-20261224/results.json)。
