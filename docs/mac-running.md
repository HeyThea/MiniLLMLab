# MiniLLMLab Mac 运行指南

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

发行包和推荐 CLI 名为 `minillmlab`。本页示例保留 `minimaconerec` 别名；`minionerec` 旧命令与模块也继续兼容。旧推荐缓存仍使用 `minionerec`，便于复用虚拟环境和模型。若旧环境仍注册了改名前的发行包，先执行 `python -m pip uninstall minimaconerec minionerec`，再安装本项目依赖。无需预训练权重的新框架配方见[框架指南](framework-quickstart.md)。

设备显式选择不可用时会报错；`--device auto` 按兼容的 CUDA 设备 → MPS → CPU 选择。CPU/MPS 的 `float32 + eager/sdpa` 已完成本地小模型训练、保存重载和目录解码检查；真实 Qwen2.5-0.5B 的既有验收使用 MPS。CUDA 代码和测试入口已实现，当前 Mac 没有 NVIDIA GPU，仍待真机验收。

## CPU、MPS 与 CUDA 切换

以下能力覆盖统一 CLI 的 `train/evaluate/history-ablation`；旧版独立训练脚本和各 SID 算法仍使用各自的设备接口。

```bash
# 保留基线 FP32/eager，只自动选择设备。
minimaconerec doctor --device auto
minimaconerec train --config mac_smoke --device auto --output-dir outputs/portable/smoke
minimaconerec evaluate --config mac_smoke --device auto --output-dir outputs/portable/smoke

# 也自动选择精度和 attention；doctor 默认检查训练所需的前向和反向。
minimaconerec doctor --device auto --dtype auto --attention auto
minimaconerec doctor --device cuda:1 --dtype bfloat16 --attention sdpa --purpose evaluate
```

`--device`、`--dtype`、`--attention` 可用于覆盖 YAML。内置 `mac_smoke/mac_baseline` 保留 `mps/float32/eager`，避免改变原实验口径；选择 `auto` 需要显式传参或修改新配置。训练与评估应使用相同的运行参数和输出目录。切换设备评估已有 checkpoint 时使用新输出目录。

| 设置 | 行为 |
|---|---|
| `device: auto` | 按可见编号检查 CUDA，再检查 MPS、CPU；记录每个被拒绝候选的原因 |
| `device: cuda` / `cuda:N` | `cuda` 固定为 `cuda:0`；`N` 是 `CUDA_VISIBLE_DEVICES` 过滤后的编号；保持单设备，不自动使用多卡 |
| `dtype: auto` | CUDA 先尝试原生 BF16，再 FP16、FP32；CPU/MPS 使用 FP32 |
| 显式 `float16/bfloat16` | 仅 CUDA；BF16 检查所选 GPU 的原生能力；不满足时直接报错 |
| `attention: auto` | 先检查 SDPA，失败则检查 eager；显式 attention 不自动替换 |
| CUDA 混合精度训练 | FP32 参数与优化器更新，FP16/BF16 autocast；FP16 由 Trainer 使用梯度缩放 |
| 推理精度 | 模型权重使用解析后的 dtype；FP32 checkpoint 可在 CPU/MPS 上重新加载 |

运行前检查会实际执行小张量的投影、因果 attention，训练时还检查反向梯度；检查发生在数据准备和模型加载前。它能发现基础设备和算子不可用，但不证明大模型能放入显存，也不覆盖任意模型的全部算子。模型加载、训练或解码途中失败时保留失败清单，不自动切换设备重跑。`flash_attention_2`、量化、多卡和分布式启动尚不在此路径的支持范围。

`doctor`、`training_manifest.json`、`evaluation_manifest.json` 的 `runtime` 字段记录请求值、实际设备／dtype／attention、参数 dtype、混合精度模式和回退原因。Trainer 与 Accelerate 使用同一设备；每轮结束恢复相关环境变量和共享设备状态，避免前一轮 FP16 污染后续 CPU/MPS 运行。

CPU/NVIDIA 主机可使用 `python -m pip install -e ".[train,dev]"`。NVIDIA 需要支持该 GPU/驱动的 PyTorch 2.8 CUDA 构建；只有 CPU 构建时，`doctor --device cuda:0` 会失败。`.[cuda]` 中的 bitsandbytes 是旧流程的可选依赖，普通 CUDA SFT 不需要安装它。MLX、ROCm、XPU 尚未接入这里的运行策略。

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

统一入口支持 `prq`、`rq_opq`、`simhash`、`rq_vae`、`rq_kmeans`、
`rq_kmeans_constrained`、`rq_kmeans_plus` 七种方法。安装全部可选依赖：

```bash
python -m pip install -e ".[train,faiss,sid]"
```

`sid` extra 提供 scikit-learn、Polars、k-means-constrained 和 POT；
神经网络量化器需要 `train`，FAISS 方法需要 `faiss`。查看帮助不加载这些可选依赖。

```bash
minimaconerec sid --method prq -- --help
minimaconerec sid --method rq_opq -- --help
minimaconerec sid --method simhash -- --help
minimaconerec sid --method rq_vae -- --help
minimaconerec sid --method rq_kmeans -- --help
minimaconerec sid --method rq_kmeans_constrained -- --help
minimaconerec sid --method rq_kmeans_plus -- --help
minimaconerec sid --method simhash -- \
  --embeddings data/Amazon/index/Industrial_and_Scientific.emb-qwen-td.npy \
  --item-meta data/Amazon/index/Industrial_and_Scientific.item.json \
  --dataset Industrial_and_Scientific \
  --seed 42 --output-dir outputs/sid/new-simhash
```

FAISS 和约束版直接生成索引；原有下划线参数继续可用：

```bash
minimaconerec sid --method rq_kmeans -- \
  --data_path /path/to/Industrial_and_Scientific.emb-qwen-td.npy \
  --dataset Industrial_and_Scientific --output_root outputs/sid/faiss

minimaconerec sid --method rq_kmeans_constrained -- \
  --data_path /path/to/Industrial_and_Scientific.emb-qwen-td.npy \
  --dataset Industrial_and_Scientific --output-dir outputs/sid/constrained \
  --k 256 --l 3
```

FAISS 导出到 `output_root/数据集名/数据集名.faiss-rq.index.json`，`--uniform`
开启 POT/Sinkhorn 均衡步骤，此 NumPy 路径禁用 POT 的 PyTorch 后端以避免 Mac OpenMP 冲突。
约束版导出 `数据集名.index.json`、
`数据集名.codebooks_constrained.npz` 和原始编码。两种实现默认使用向量行号作为商品 ID。

RQ-VAE 和 RQ-KMeans+ 分为 `fit` 训练、`encode` 导出；省略 `fit` 也兼容原训练参数：

```bash
minimaconerec sid --method rq_vae -- fit \
  --data_path /path/to/Industrial_and_Scientific.emb-qwen-td.npy \
  --device cpu --output-dir outputs/sid/rq-vae-training

minimaconerec sid --method rq_kmeans_plus -- fit \
  --data_path /path/to/Industrial_and_Scientific.emb-qwen-td.npy \
  --pretrained_codebook_path outputs/sid/constrained/Industrial_and_Scientific.codebooks_constrained.npz \
  --e_dim 2560 --device cpu --output-dir outputs/sid/rq-plus-training

minimaconerec sid --method rq_vae -- encode \
  --data_path /path/to/Industrial_and_Scientific.emb-qwen-td.npy \
  --checkpoint /path/to/best_collision_model.pth --output-dir outputs/sid/rq-vae

minimaconerec sid --method rq_kmeans_plus -- encode \
  --data_path /path/to/Industrial_and_Scientific.emb-qwen-td.npy \
  --checkpoint /path/to/best_collision_model.pth --output-dir outputs/sid/rq-plus
```

训练输出 checkpoint 子目录；`encode` 从 checkpoint 的配置恢复网络结构，默认使用 CPU，
支持 `--item-ids` 指定向量行到商品 ID 的 JSON 列表。RQ-KMeans+ 的 `--e_dim` 必须等于
实际向量维度，上例的 2560 仅适用于对应维度。训练省略 `--device` 时沿用旧脚本的 `cuda:0`。
导出默认保留输入文件名前缀，例如 `Industrial_and_Scientific.index.json`；已有索引需要
新输出目录或显式 `--overwrite`。RQ-VAE 沿用最后一级 Sinkhorn 碰撞重分配（可能仍有碰撞），
RQ-KMeans+ 沿用编码加一和碰撞组内按行号追加后缀的规则。

SimHash 接收无 padding 行的 `[商品数, 向量维度]` NumPy 矩阵，输出三段语义码与一段消碰撞后缀。替换 SID 算法后需重新生成交互 CSV 中的历史和目标 SID，保持商品 ID 对齐；不能仅替换 index 文件。目录和解码器支持实际 SID 长度，碰撞情况会进入报告。

## 验收产物与检查

每轮保留配置、包版本、源码指纹、数据指纹与样本 ID；训练保留 SID 初始化诊断、监督统计、实际更新 / 曝光数和 checkpoint；评估保留逐样本预测、热门基线、候选多样性、HR@1、HR@10、NDCG@10 与报告。MPS 内存为同步后的当前分配量，不作为峰值显存。

```bash
python -m pip install -e ".[train,dev,faiss,sid]"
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

每次 push、pull request 和手动运行均执行托管 CPU 检查。两个 Python 环境共用从 PyTorch CPU 索引下载的 wheel。修改工作流后可在仓库根目录运行 `actionlint`，自托管标签已在 `.github/actionlint.yaml` 中声明。

要启用 MPS，请在仓库 [Settings → Actions → Runners](https://github.com/HeyThea/MiniLLMLab/settings/actions/runners) 中注册带 `mps` 标签的 macOS ARM64 运行机。确认在线后选择触发方式。

- 单次验收可在 [Actions](https://github.com/HeyThea/MiniLLMLab/actions/workflows/mac-pipeline.yml) 中选择 **Run workflow**，勾选 `run_mps`。手动运行以该选项为准。
- 自动验收可在 **Settings → Secrets and variables → Actions → Variables** 中将仓库变量 `ENABLE_MPS` 设为 `true`。此后 push 和同仓库 pull request 会运行 MPS，来自 fork 的 pull request 仍只执行托管 CPU 检查。

没有运行机时保持默认设置即可。跳过或排队的任务不代表硬件验收通过。

每次运行创建独立虚拟环境和输出目录，首次下载公开的 `Qwen/Qwen2.5-0.5B` 权重到 Hugging Face 缓存。安装依赖和下载权重需要网络。后续使用 `mac_smoke` 的本地缓存模式，固定 MPS、float32 和 eager attention，依次执行数据准备、训练、评估。`.github/scripts/check_mps_results.py` 核对实际设备、两次参数更新、样本曝光数、有限验证损失、checkpoint 校验和、四条合法预测和重算指标。小规模检查只验证链路，不要求短训练超过热门基线。

任务上传环境、测试 XML、训练和评估清单、预测及 `mps_acceptance.json`，保留七天；模型权重和虚拟环境不上传。

新增 `.github/workflows/cuda-runtime.yml` 提供手动触发的 NVIDIA 验收，要求在线的 `self-hosted, linux, x64, cuda` runner。先运行显式 CUDA `doctor`，没有可用 CUDA 会直接失败，再执行设备策略及小模型训练／重载／解码测试。FP32、FP16、BF16 与 `cuda:1` 分项记录；不支持原生 BF16 或只有一张可见 GPU 时，对应用例跳过，不能据此声称这些能力已验收。

本地可执行 `python -m pytest tests/test_device_runtime.py -rs` 查看各项通过和跳过原因。CPU/MPS 与模拟 CUDA 策略测试不替代 NVIDIA 真机测试；本次实现尚未运行 CUDA 工作流。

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
