# MiniMacOneRec Mac 运行指南

本项目提供可安装 Python 包和统一 CLI，完成数据准备、SFT、目录约束评估、同样本对比与扩展实验。Apple Silicon 的 MPS 已经过真实 Qwen2.5-0.5B 训练和解码验收。

## 安装与环境检查

在项目根目录执行；已验证 Python 3.12.14：

```bash
python3.12 -m venv "$HOME/.cache/minionerec/mac-venv"
source "$HOME/.cache/minionerec/mac-venv/bin/activate"
python -m pip install -r requirements-mac.txt
minimaconerec doctor --device mps
minimaconerec doctor --device cpu
```

`requirements-mac.txt` 固定本轮训练依赖；`pyproject.toml` 的 `train` 提供训练环境，`dev` 提供构建和测试，`faiss` 是 PRQ / RQ+OPQ 的可选依赖。不安装 CUDA 专属依赖即可运行 Mac 链路。

发行包和推荐 CLI 名为 `minimaconerec`。`minionerec` 旧命令与模块继续兼容；缓存路径仍使用 `minionerec`，便于复用已有虚拟环境和模型。若旧环境仍注册了改名前的发行包，先执行 `python -m pip uninstall minionerec`，再安装本项目依赖。

设备显式选择不可用时会报错；`--device auto` 按 CUDA → MPS → CPU 选择。CPU/MPS 的已验证配置为 `float32` 与 `eager` attention。CPU 完成基础测试，真实 Qwen 训练以 MPS 为本轮验收设备。

默认 `model: Qwen/Qwen2.5-0.5B`、`local_files_only: true` 只读取本机缓存。若权重在其他本地目录，可新建配置：

```yaml
extends: mac_smoke
workspace: /absolute/path/to/MiniMacOneRec
model: /absolute/path/to/local/model
output_dir: outputs/mac/my-smoke
```

该目录需包含 Transformers 可读取的模型权重、配置与 tokenizer。用 `--config /path/to/my-config.yaml` 启动。`workspace` 未指定时，内置配置以当前目录为工作区；自定义配置中的相对 `workspace` 以配置文件目录为基准。

## 最小链路验收

在项目根目录执行：

```bash
minimaconerec prepare --config mac_smoke
minimaconerec train --config mac_smoke
minimaconerec evaluate --config mac_smoke
minimaconerec compare --config mac_smoke \
  --output-dir outputs/mac/smoke-comparison outputs/mac/smoke
```

也可用 `python mac.py ...`、`python -m minimaconerec ...` 或兼容的 `python -m minionerec ...` 调用同一入口。

`mac_smoke` 固定 seed 42，每个任务组 8 条、共 24 条训练数据，验证 8 条，测试前 4 条；micro batch 1、梯度累积 2、参数更新 2 次。其目的是验收加载、监督、更新、保存、解码与指标复核，不要求短训练超过基线。

运行目录已有配置、checkpoint 或预测时，程序会校验或拒绝覆盖。每次新实验给 `prepare/train/evaluate` 使用相同的新 `--output-dir`；`compare` 使用独立输出目录。已有预测可直接 `compare` 重算。

从任意目录启动已安装 CLI 时，指定工作区：

```bash
minimaconerec prepare --config mac_smoke \
  --workspace /absolute/path/to/MiniMacOneRec \
  --output-dir outputs/mac/new-smoke
```

## 正式基线与完整测试

`mac_baseline` 使用已固定的 3,000 条训练样本、128 条验证样本和完整 4,533 条测试，375 次参数更新、有效 batch 8，实际为 1 轮。它读取随仓库保留的 [固定样本包](../data/baselines/Industrial_and_Scientific_1000_seed42/README.md)，并校验原始训练文件、目录、元数据和固定样本文件指纹。

```bash
minimaconerec prepare --config mac_baseline
minimaconerec train --config mac_baseline
minimaconerec evaluate --config mac_baseline
```

完整训练比最小验证耗时更长。可直接评估已有 checkpoint：

```bash
minimaconerec evaluate --config mac_baseline \
  --checkpoint /absolute/path/to/final_checkpoint \
  --output-dir outputs/mac/new-full-evaluation
```

训练与推理默认共用 `shared` 提示词。`--prompt-style legacy_eval` 仅用于复核历史推理口径；两种提示词的结果不能混入同一受控对比。

同样本对比：

```bash
minimaconerec compare --config mac_baseline \
  --output-dir outputs/mac/new-comparison \
  /path/to/run-seed42 /path/to/run-seed43 /path/to/run-seed44
```

比较前验证预测校验和、输入数据指纹、样本身份、顺序、目标、候选合法性与提示词协议。热门基线只使用原始训练目标的频次。均值与跨 seed 样本标准差分列；配对 HR 差值区间采用正态近似，小样本仅作诊断。旧格式预测需同目录保存 `evaluation_full.json`，并核对逐样本结果与原指标；复用不会重新训练或推理。

## 扩展实验

带权最小训练：

```bash
minimaconerec train --config configs/mac_weighted_smoke.yaml
```

`training.task_weights` 调整各任务的监督权重，`training.sid_loss_weight` 调整 SID token 权重。带权损失为每个 microbatch 内加权 token 损失之和除以有效权重之和，再按梯度累积平均；所有权重为 1 时使用 Transformers 原损失。带权验证损失与原损失口径不同，不能直接据此判定模型更好。

固定模型，检查历史是否影响输出：

```bash
minimaconerec history-ablation --config mac_baseline \
  --checkpoint /absolute/path/to/final_checkpoint \
  --test-samples 32 --output-dir outputs/mac/new-history-ablation
```

程序用同一批样本、同一 checkpoint 运行原历史、移除历史、打乱顺序三种输入，核对模型指纹，保存指标及首位 / Top10 集合变化数。省略 `--test-samples` 使用完整测试。它用于诊断历史响应，超参数选择仍应在验证集上进行。

现有 SID 算法通过统一入口调用：

```bash
minimaconerec sid --method prq -- --help
minimaconerec sid --method rq_opq -- --help
minimaconerec sid --method simhash -- --help
minimaconerec sid --method simhash -- \
  --embeddings data/Amazon/index/Industrial_and_Scientific.emb-qwen-td.npy \
  --item-meta data/Amazon/index/Industrial_and_Scientific.item.json \
  --dataset Industrial_and_Scientific \
  --seed 42 --output-dir outputs/sid/new-simhash
```

SimHash 接收无 padding 行的 `[商品数, 向量维度]` NumPy 矩阵，输出三段语义码与一段消碰撞后缀。替换 SID 算法后需重新生成交互 CSV 中的历史和目标 SID，保持商品 ID 对齐；不能仅替换 index 文件。目录和解码器支持实际 SID 长度，碰撞情况会进入报告。

## 验收产物与检查

每轮保留配置、包版本、源码指纹、数据指纹与样本 ID；训练保留 SID 初始化诊断、监督统计、实际更新 / 曝光数和 checkpoint；评估保留逐样本预测、热门基线、候选多样性、HR@1、HR@10、NDCG@10 与报告。MPS 内存为同步后的当前分配量，不作为峰值显存。

```bash
python -m pip install -e ".[train,dev,faiss]"
python -m pytest
python -m pytest sid_generation/tests
python -m build --wheel --outdir "$HOME/.cache/minimaconerec/wheels"
```

默认 `pytest` 运行应用测试，第二条命令运行 SID 算法测试，二者使用独立进程。已实测本机 PyTorch 与 FAISS 同进程加载两份 OpenMP 运行库会在 FAISS 线程接口中止；CLI 的 SID 命令使用独立子进程。CI 同样分开运行两组测试。

完整测试含外部 API 集成测试，未配置对应 API key 时跳过；本轮验收不调用外部 API。

## GitHub CI 的 Mac/MPS 检查

工作流 `.github/workflows/mac-pipeline.yml` 包含两项检查：

| 任务 | 运行环境 | 检查内容 |
|---|---|---|
| CPU | GitHub 托管 Ubuntu、Python 3.12 | 安装、打包、CLI、应用测试和 SID 测试 |
| Mac/MPS | 自托管 Apple Silicon、Python 3.12，标签 `self-hosted, macOS, ARM64, mps` | MPS 可用性、应用测试（含 CPU/MPS 前向对比）、SID 测试、真实 Qwen 两步训练和四条样本解码 |

Mac/MPS 任务要求实际可用的 MPS 后端，并关闭 `PYTORCH_ENABLE_MPS_FALLBACK`。硬件不可用、训练或解码失败、产物校验失败都会使任务失败。仅设置 macOS 运行机标签不能证明 MPS 可用。

在仓库 [Settings → Actions → Runners](https://github.com/HeyThea/MiniMacOneRec/settings/actions/runners) 中选择 **New self-hosted runner → macOS → ARM64**，按页面命令安装，并在注册时增加 `mps` 标签。保持运行机在线；没有匹配的在线运行机时，Mac/MPS 任务会排队，不能视为检查通过。工作流在 push、同仓库 pull request 或手动运行时执行；fork pull request 只执行托管 CPU 检查。

每次运行创建独立虚拟环境和输出目录，首次下载公开的 `Qwen/Qwen2.5-0.5B` 权重到 Hugging Face 缓存。安装依赖和下载权重需要网络。后续使用 `mac_smoke` 的本地缓存模式，固定 MPS、float32 和 eager attention，依次执行数据准备、训练、评估。`.github/scripts/check_mps_results.py` 核对实际设备、两次参数更新、样本曝光数、有限验证损失、checkpoint 校验和、四条合法预测和重算指标。小规模检查只验证链路，不要求短训练超过热门基线。

任务上传环境、测试 XML、训练和评估清单、预测及 `mps_acceptance.json`，保留七天；模型权重和虚拟环境不上传。

在已安装依赖且已有模型缓存的 Mac 上，可以运行同一组链路检查：

```bash
MPS_ACCEPTANCE_DIR="$(mktemp -d "${TMPDIR:-/tmp/}minimaconerec-mps.XXXXXX")"
export PYTORCH_ENABLE_MPS_FALLBACK=0
minimaconerec doctor --device mps
minimaconerec prepare --config mac_smoke --device mps --output-dir "$MPS_ACCEPTANCE_DIR"
minimaconerec train --config mac_smoke --device mps --output-dir "$MPS_ACCEPTANCE_DIR"
minimaconerec evaluate --config mac_smoke --device mps --output-dir "$MPS_ACCEPTANCE_DIR"
python .github/scripts/check_mps_results.py "$MPS_ACCEPTANCE_DIR"
```

本轮结果见 [实施验收报告](experiments/acceptance-20261222/report.md)，全部保留结果见 [实验索引](experiments/README.md)，实验问题与结论见 [学习笔记](minionerec-mac-learning.md)，模块边界见 [项目结构](project-structure.md)。

源码、配置、测试、说明文档和固定样本包随仓库保存。`outputs/`、模型权重、完整预测、日志、虚拟环境和构建产物仅在本地保留；发布文档使用相对链接，来源目录和哈希用于追溯本地实验，不要求远端包含原始运行目录。
