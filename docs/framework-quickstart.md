# MiniLLMLab 当前框架使用指南

本页描述已经实现的 API；[设计方案](design/framework-design.md)描述长期目标。
当前可运行文本和推荐 SFT、独立测试与多 seed 标题消融。LoRA、参数搜索与恢复训练尚未实现。

## 运行与查看结果

```bash
python -m pip install -e ".[train]"
minillmlab recipes
minillmlab run --recipe text_sft_tiny --device cpu --output-dir outputs/lab/text-cpu
minillmlab run --recipe rec_sft_tiny --device auto --evaluate-test --output-dir outputs/lab/rec-final
minillmlab verify outputs/lab/rec-final
```

两个 tiny 配方默认更新 2 次，模型 seed 为 42。它们使用合成数据与随机小模型，
用于检查监督、参数更新、保存重载和预测。它们不替代 Qwen 正式数据实验。
模型缓存在 `~/.cache/minillmlab/`，已有推荐模型与虚拟环境缓存保持原路径。

默认运行没有测试指标。`--evaluate-test` 表示在固定配置训练、验证和保存后执行一次最终测试；
不要依据这次测试结果反复调整参数。后续的 BudgetedSearch 将独立实现验证集选参。

| 文件 | 可核验内容 |
|---|---|
| `experiment.json` | 请求配置、生效 Runtime、环境与源码指纹、各集合身份、实际训练预算、产物哈希 |
| `training.json` | 验证损失、实际样本曝光、监督位置、训练耗时；推荐任务另含 SID 初始化诊断 |
| `validation_predictions.jsonl` | 保存重载后的逐样本预测 |
| `test_predictions.jsonl` | 仅显式最终测试时生成 |
| `metrics.json` | 去除目标两端空白后的完全匹配率，分母为对应集合全部样本数；SID 按完整序列比较 |
| `checkpoint/` | 模型、tokenizer、配置与文件校验；仅用于推理 |

完成前产物位于 `<output-dir>.incomplete`；所有步骤成功才以同一文件系统目录重命名发布。
失败和中断记录留在 `.incomplete/experiment.json`，`verify` 拒绝将其视为完整实验。
再次运行选择新目录，不覆盖已有成功或失败记录。

## Python API

```python
from minillmlab import DatasetView, Experiment, Pipeline, SFT, TextTask
from minillmlab.recipes import tiny_model

train = DatasetView(
    [{"sample_id": "example-1", "source_id": "raw-1", "input": "say yes", "target": "yes"}],
    role="train", schema="text",
)
validation = DatasetView(
    [{"sample_id": "example-2", "source_id": "raw-2", "input": "say no", "target": "no"}],
    role="validation", schema="text",
)
pipeline = Pipeline([
    ("task", TextTask(instruction="Complete the response.")),
    ("model", SFT(model=str(tiny_model()), device="auto", training={"max_steps": 2})),
])
pipeline.set_params(model__cutoff_len=128)
output = Experiment(pipeline, "outputs/lab/python-api").run(train, validation=validation)
Experiment.verify(output)

# checkpoint 保存的是推理模型；任务变换由调用者显式提供。
model = SFT.load(output / "checkpoint", device="cpu")
predictions = model.predict(TextTask().transform(validation))
print(predictions)
```

改用本地预训练权重时，将 `model` 指向 Hugging Face 兼容目录；默认 `local_files_only=True`。
`SFT` 构造阶段只保存配置，`fit` 才加载权重。它执行全参数微调，使用大模型前自行选择合适训练预算。

## 必须遵守的数据与状态契约

- 先切分原始记录，再构造/扩增任务。`source_id` 是扩增前来源记录的稳定标识，
  不能为了绕过检查给同一来源在不同集合换名字；框架按它检查 train/validation/test 是否重叠，
  不会自动识别被错误编号的重复内容。`sample_id` 在各集合内唯一。
- `DatasetView.records` 返回副本。`Transformer.fit` 只接受训练集合；
  Pipeline 对验证、测试和预测只调用已拟合组件的 `transform`。
- Transformer 必须保持样本身份、顺序和数量；需要扩行时实现独立 `DatasetBuilder.build`。
  真实推荐配方用 `RecommendationBuilder` 从固定交互切分构造多个监督任务。
- `clone()` 复制构造配置，清除已拟合权重和状态；`set_params` 后需要重新训练。
  Pipeline 的具名参数采用 `model__cutoff_len` 格式，支持替换整个组件。
- `fit` 每次重新加载基础模型。`SFT.load` 仅恢复推理权重；
  optimizer、scheduler、随机状态和数据游标尚未保存，不支持 `resume`。
- `Experiment` 接受实现了 `fit`、`predict`、`save` 与类方法 `load` 的 `Estimator`。
  `save(path)` 返回检查点路径。发布前用相同的验证特征比较重载前后的预测。
  自定义指标可继承 `EvaluationProtocol` 并实现 `evaluate`，所有任务都先校验样本身份和顺序。
  [数值估计器测试](../tests/test_architecture.py) 展示了无需 Torch 的完整用法。
- 检查点保存估计器。自定义 Transformer 的已拟合状态需要调用者保存和恢复。
  内置 `TextTask` 与 `RecommendationTask` 使用固定模板。

## 运行组件

`components` 是内置的 `ComponentRegistry`。配方通过已登记名称实例化组件，未知名称会被拒绝。
可用独立注册表组合自己的组件，避免修改内置表。

```python
from minillmlab import ComponentRegistry, TextTask

registry = ComponentRegistry()
registry.register("my_text", TextTask)
task = registry.create("my_text", instruction="Reply with one word.")
```

`RunContext` 管理单次 SFT 的设备、精度、目录、线程和随机种子。
`ArtifactStore` 为实验独占暂存目录，保存失败记录，并校验已发布文件。

## 真实推荐实验

v0.2.0 将推荐数据准备、目录约束解码和热门基线接入 `Pipeline` 与 `Experiment`。从仓库根目录运行，先按[运行指南](mac-running.md)缓存 Qwen2.5-0.5B，也可用 `--model` 指向本地 Hugging Face 模型目录。安装 wheel 后在仓库外执行时，用 `--workspace` 指向包含 `data/` 的仓库根目录。

| 配方 | 内置配置 | 训练记录 | 更新次数 | 验证 | 显式测试 |
|---|---|---:|---:|---:|---:|
| `rec_sft_local` | `mac_smoke` | 24 | 2 | 8 | 4 |
| `rec_sft_baseline` | `mac_baseline` | 3,000 | 375 | 128 | 4,533 |

```bash
minillmlab run --recipe rec_sft_local --output-dir outputs/lab/local
minillmlab run --recipe rec_sft_baseline --evaluate-test --output-dir outputs/lab/baseline
minillmlab verify outputs/lab/baseline
minillmlab compare outputs/lab/baseline --output-dir outputs/lab/recomputed
```

内置配方默认自动选设备。传入 `--config` 时使用指定的推荐 YAML（含 `extends` 继承）或内置配置替代默认配置。命令行显式指定的设备、精度、attention、模型、模型 seed、更新次数和输出目录优先。相对数据与输出路径按 workspace 解析，`--seed` 保留独立的数据抽样 seed。使用冻结包时，准备流程会核对样本清单、原始训练数据和商品目录的指纹。

例如，复用已有的标题消融 A 组，只训练“历史 → 下一商品 SID”：

```bash
minillmlab run --recipe rec_sft_baseline --config configs/alignment_a_main.yaml \
  --device auto --seed 43 --output-dir outputs/lab/a-seed43
```

Python 调用同一个实验入口：

```python
from minillmlab.recipes import run_recipe

output = run_recipe("rec_sft_local", "outputs/lab/local-python", device="cpu", evaluate_test=True)
```

`RecommendationBuilder` 先按训练、验证和测试来源划分，再构造四种任务。由同一交互扩展出的 `history_to_sid` 与 `history_to_title` 共用来源标识，标题与 SID 双向任务使用静态目录。训练保留原流程的两段提示词编码、监督掩码、SID 初始化和数据顺序。`supervision.json` 记录训练与验证编码指纹，`experiment.json` 的 `recipe` 记录生效配置和数据来源。

`CatalogDecoder` 默认使用 10 个 beam 生成 10 个合法且互异的完整 SID。`prediction` 是第一名，`predicted_sids` 保存有序候选，`candidate_item_ids` 保留碰撞组。热门基线按原始训练集目标频次计算。查看 `validation_report.md` 和 `metrics.json` 的 `validation.model`、`validation.popularity`，可核对 HR、NDCG、覆盖与集中度。

单次 `run` 仅在指定 `--evaluate-test` 时读取测试 CSV，并在重载检查成功后生成 `test_predictions.jsonl`、`test_popularity_predictions.jsonl`、`evaluation_manifest.json` 和 `report.md`。使用 `compare` 可以混合传入新旧结果目录，比较前会校验测试身份、顺序、目标、候选目录与解码协议。不同样本范围的 local 和 baseline 需分别比较。

### 分阶段评估与批量消融

对于已完成的真实推荐实验，可单独读取检查点做测试。下例复用前面的 `outputs/lab/local`，保持训练目录不变。独立测试目录的 `experiment.json` 用 `parent_sha256` 记录所用训练清单的指纹。

```bash
minillmlab evaluate-test --experiment outputs/lab/local --output-dir outputs/lab/local-test
minillmlab verify outputs/lab/local-test
minillmlab compare outputs/lab/local-test --output-dir outputs/lab/local-check
minillmlab alignment-ablation --budget matched_steps --dry-run
minillmlab alignment-ablation --budget matched_main --dry-run
```

`alignment-ablation` 通过 `ExperimentGroup` 分进程执行。默认每种预算包含 A/B/C 三组、每组 42/43/44 三个模型 seed。去掉 `--dry-run` 会执行所选预算的整组实验。准备阶段预先核对测试身份，训练进程只加载训练与验证，独立测试进程读取已发布的检查点。详见[标题消融运行与验收](experiments/alignment-ablation-design.md#运行脚本)。

原有 `minillmlab prepare/train/evaluate/compare/sid` 命令、旧包导入和旧配置继续可用。

## 验证范围

```bash
python -m pytest tests/test_architecture.py tests/test_minillmlab.py tests/test_recommendation_recipes.py
python -m pytest tests
python -m pytest sid_generation/tests
```

应用与 SID 测试分进程执行。新框架包含真实 CPU/MPS/CUDA 的双任务小模型用例；
没有相应硬件的普通开发环境会标记跳过。专用 MPS/CUDA 工作流先强制执行硬件 doctor，
缺硬件必须失败。CPU/MPS 实测不能替代 NVIDIA 真机验收。
