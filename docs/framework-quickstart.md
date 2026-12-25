# MiniLLMLab 当前框架使用指南

本页描述已经实现的 API；[设计方案](design/framework-design.md)描述长期目标。
新框架目前覆盖组件契约和两个 SFT 任务，LoRA、参数搜索与恢复训练尚未实现。

## 运行与查看结果

```bash
python -m pip install -e ".[train]"
minillmlab recipes
minillmlab run --recipe text_sft_tiny --device cpu --output-dir outputs/lab/text-cpu
minillmlab run --recipe rec_sft_tiny --device auto --evaluate-test --output-dir outputs/lab/rec-final
minillmlab verify outputs/lab/rec-final
```

`--max-steps` 默认 2；`--seed` 默认 42。tiny 配方使用合成数据与随机小模型，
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
  当前提供 Builder 基类，尚无通用切分/扩增器。
- `clone()` 复制构造配置，清除已拟合权重和状态；`set_params` 后需要重新训练。
  Pipeline 的具名参数采用 `model__cutoff_len` 格式，支持替换整个组件。
- `fit` 每次重新加载基础模型。`SFT.load` 仅恢复推理权重；
  optimizer、scheduler、随机状态和数据游标尚未保存，不支持 `resume`。
- Experiment 当前只发布 SFT checkpoint。任意 Transformer 的已拟合状态还没有通用序列化，
  重载时必须按自己的任务显式恢复变换；内置 TextTask/RecommendationTask 是固定模板。

## 推荐任务与历史链路

`RecommendationTask` 支持 `history_to_sid`、`sid_to_title`、`title_to_sid`、
`history_to_title`，复用原推荐提示词。传入 `SFT(catalog=...)` 后新增 SID 词表、
独立正态初始化；输出 SID 的任务使用目录约束解码。当前通用接口输出 Top1，
报告完全匹配率；完整 HR@K/NDCG@K 和热门基线仍使用原 `evaluate/compare` 链路。

`minillmlab prepare/train/evaluate/compare/sid` 与旧配置兼容。新 `run` 当前只接收两个内置
tiny 配方；设计文档中的目标 YAML schema 尚未作为新配置格式发布。

## 验证范围

```bash
python -m pytest tests/test_minillmlab.py
python -m pytest tests
python -m pytest sid_generation/tests
```

应用与 SID 测试分进程执行。新框架包含真实 CPU/MPS/CUDA 的双任务小模型用例；
没有相应硬件的普通开发环境会标记跳过。专用 MPS/CUDA 工作流先强制执行硬件 doctor，
缺硬件必须失败。CPU/MPS 实测不能替代 NVIDIA 真机验收。
