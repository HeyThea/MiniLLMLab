# MiniLLMLab 模块化 LLM 学习框架完整设计方案

方案于 2026-12-26 更新，当前包版本为 v0.2.0，开发目标为 v0.3.0。

真实 Amazon 推荐实验已接入 MiniLLMLab。通用设备、训练、编码与产物管理由框架维护，推荐数据和 SID 算法集中在推荐任务包。旧包转发命令和导入。
单次实验按 Estimator 接口检查重载一致性，批量标题消融按 ExperimentGroup 调度。具体入口见[框架使用指南](../framework-quickstart.md)和[当前项目结构](../project-structure.md)。

本地组件注册、训练上下文、评估协议和产物管理已有首版实现。开发版支持独立模型加载、全参数或 LoRA 适配及统一生成配置。通用能力匹配、变换状态序列化、预算搜索与恢复训练仍在规划中。第 8 节保留早期验收结果，其余目标 API、目录及新 YAML schema 为设计示例。

本文整合框架设计、测试评审和 CPU / Apple MPS / NVIDIA CUDA 的运行要求。文中的新增接口、目录、配置和 CI 矩阵是目标设计，尚未实现或验收的能力不视为现有功能。现有使用方式见 [Mac 运行指南](../mac-running.md)，当前源码边界见 [项目结构](../project-structure.md)。

**设计结论：以组件契约为基础，以 Recipe 组合实验，以 Track 组织学习，以 Experiment 和 BudgetedSearch 管理执行与比较；PyTorch 统一承载 CPU、MPS、CUDA，MLX 作为后续独立引擎。**

阅读顺序：第 1–2 节明确边界与架构；第 3–4 节规定接口和运行契约；第 5 节给出方向与方法清单；第 6–7 节规定实验、测试和发布；第 8 节给出实施路径；第 9–11 节提供目标配置、扩展方式和决策记录。

## 1. 目标与首版范围

将基于 MiniOneRec 的本地实验项目扩展并命名为 MiniLLMLab，供个人在本地学习、组合组件并复现实验。CPU、Apple Silicon MPS、NVIDIA CUDA 是主执行路径的三个正式目标；Mac 是重要学习环境，框架接口不绑定 Mac。

框架统一管理组件参数、组件组合、未训练实例克隆和模型选择，并为 LLM 定义生成、环境交互、训练预算、模型产物和设备能力检查的接口与运行契约。

第一版以单机单设备为边界：支持指定 CUDA 设备；多卡并行、分布式训练在独立执行策略中扩展。GPU 首期以 NVIDIA CUDA 为验收目标，AMD ROCm、Intel XPU 等通过后续适配及真实硬件测试扩展，不将 CUDA 验收泛化为所有 GPU 已支持。

首版共同验收用例为：一个推荐任务和一个普通文本任务，通过同一套核心组件，在 CPU、MPS、CUDA 分别完成小模型训练、保存、重新加载、预测与评估。没有某类硬件时可以完成实现和 CPU 检查，该后端的发布状态仍为“待硬件验收”。

### 1.1 用户体验与成功标准

| 用户操作 | 框架应提供的体验 | 可核验结果 |
|---|---|---|
| 学习一个方法 | 先读最小机制，再查看真实张量，最后运行 tiny 配方 | 张量形状、mask、监督位置、运行命令和自检题 |
| 替换一个算法 | 替换对应组件或配置节点，保留任务与评估协议 | 合法组合通过检查；不合法组合说明具体冲突 |
| 组合多个方法 | 例如 SFT + LoRA + SID 解码，或 RAG + 重排 | 可训练参数、数据流和依赖可检查 |
| 切换设备 | 同一配方使用 CPU、MPS 或指定 CUDA 卡 | 请求配置、生效配置和设备实测分别保存 |
| 搜索参数 | 指定搜索空间、验证指标与资源预算 | 每个 trial 独立、失败可追溯、测试集不参与选择 |
| 对比实验 | 按任务、配方、seed、预算和设备分组 | 对齐样本的质量指标与有明确口径的成本指标 |
| 中断后继续 | 恢复到已经提交的 checkpoint 边界 | 记录恢复范围、来源和等价性级别 |

首个框架版本必须能回答：**“相同数据与预算下，只替换这个组件，效果和成本发生了什么变化？”** tiny 实验用来证明机制和链路，质量结论需要独立的正式实验。

### 1.2 首版范围与暂缓项

首版包含：本地 Python API 和 CLI、版本化配置、单进程单设备、公共契约、普通文本与推荐两条任务路径、SFT/全参数微调、LoRA、基础参数搜索、checkpoint、评估和证据管理。LoRA 进入正式能力前必须通过新增词表组合测试。

暂缓：通用 DAG 调度、多租户服务、分布式训练、在线推荐服务、自动部署、复杂网页控制台、任意外部插件自动执行。DPO、GRPO、RAG、推测解码等按 Track 分阶段加入，不作为首版基础架构的前置条件。

项目品牌与发行包使用 MiniLLMLab / `minillmlab`。`minimaconerec`、`minionerec` 兼容入口继续有效；README、致谢和上游 README 保留 MiniOneRec 的来源与贡献关系。历史实验保留当时的名称与数值。

## 2. 架构与职责

| 概念 | 职责 | 示例 |
|---|---|---|
| Track | 学习路线、任务、方法清单及配方索引 | Generative Efficiency、Decision & RL |
| Task | 输入输出、监督信号和评估协议 | 下一商品预测、偏好学习、工具调用 |
| Component | 可独立替换、具有契约的算法组件 | LoRA、DPO、BM25、目录约束解码 |
| Recipe | 将组件、任务、预算和运行配置组合为实验 | Qwen + LoRA + SFT + SID 解码 |
| Experiment | 校验、调度、记录、失败处理和比较 | 单次实验、多 seed 实验、参数搜索 |

Track 复用公共组件，不复制训练器和运行后端。同一个算法可服务多个任务；同一个任务可以替换多个算法。

```text
Python API / CLI
        │
Track 配方 → Experiment / Search
                    │
             公共组件与任务协议
                    │
             Runtime 执行适配
             ├── PyTorch → CPU / MPS / CUDA
             └── MLX → 原生 CPU / Apple GPU（可选）
                    │
              版本化实验产物
```

推荐目录职责如下；按真实实现逐步引入，不预先建立空目录树：

```text
src/minillmlab/
├── core/           # 协议、配置、注册、运行上下文、产物
├── data/           # 类型、切分、样本构造、编码、采样
├── tasks/          # 文本、推荐、偏好、交互任务定义
├── models/         # 模型描述、加载和结构
├── adaptation/     # 全参数微调、LoRA 等
├── objectives/     # 监督、偏好、蒸馏目标
├── training/       # SFT、DPO、在线 RL 执行流程
├── inference/      # 采样、解码、缓存、推测解码
├── retrieval/      # 索引、召回、重排
├── environments/   # Bandit、推荐、工具交互环境
├── evaluation/    # 指标、比较协议、资源测量
├── experiments/   # 生命周期、预算、事件、产物发布
├── search/         # 参数空间、搜索及预算
├── runtimes/       # PyTorch、MLX
└── tracks/         # 任务及配方
```

批处理 Pipeline 服务数据变换、训练和预测；交互 Loop 服务策略、工具或环境之间的多步反馈。SFT、DPO 和 GRPO 使用各自训练流程，不仅替换一个 loss 函数。首版无需通用 DAG 引擎。

### 2.1 运行层次

```mermaid
flowchart TD
    Entry["Python API / CLI"] --> Recipe["Track 选择 Recipe"]
    Recipe --> Experiment["Experiment / BudgetedSearch"]
    Experiment --> Validation["类型、能力、预算与协议检查"]
    Validation --> Batch["批处理 Pipeline"]
    Validation --> Loop["交互 / Rollout Loop"]
    Batch --> Components["Task、Model、Adapter、Objective、Decoder"]
    Loop --> Components
    Components --> Runtime["Runtime：PyTorch / 可选 MLX"]
    Runtime --> Devices["CPU / MPS / CUDA；引擎内独立设备"]
    Experiment --> Artifacts["事件、checkpoint、预测、指标与报告"]
```

Track 是组织入口，实际训练逻辑位于共享模块。Recipe 是声明式组合，不持有已经加载的模型。Experiment 是生命周期管理者；Runner 执行具体训练或交互流程；Runtime 负责设备与引擎语义，不参与任务标签的定义。

### 2.2 依赖方向与模块职责

| 模块 | 核心职责 | 边界 |
|---|---|---|
| `core` | 参数协议、类型、配置 schema、注册表、错误、状态事件 | 不导入具体 Task、Transformers 或 MLX |
| `data` | 数据版本、切分、DatasetBuilder、Transformer、缓存 | 不负责优化器或设备选择 |
| `tasks` | 输入／目标定义、编码、解码语义、指标和基线 | 不自行复制通用训练循环 |
| `models` | ModelSpec、模型加载器、词表能力、模型身份 | 实例由执行阶段创建，不进入配置哈希 |
| `adaptation` | 全参数、LoRA、可训练参数与新增词表策略 | 不自行选择验证／测试样本 |
| `objectives` | SFT、偏好、蒸馏、策略目标与归一化定义 | 不负责检索、环境推进或 checkpoint 选择 |
| `training` / `inference` | 算法执行器、优化器、调度器、生成与缓存 | 通过 Runtime 操作张量与设备 |
| `retrieval` / `environments` | 检索索引、环境、工具和交互协议 | 输出有类型的结果，保留版本及时间边界 |
| `evaluation` | 指标、协议核验、共同样本比较和成本测量 | 不自行训练模型或用测试指标改配方 |
| `experiments` / `search` | 生命周期、预算、trial、选择与结果汇总 | 不实现模型层、奖励公式或 attention |
| `runtimes` | torch/mlx 各自的设备、精度、内存、同步和状态适配 | 不把一种引擎的张量暴露为跨引擎合同 |
| `tracks` | 学习材料、recipe 清单、实验问题及检查入口 | 原则上不放算法副本 |

新增 `tasks` 承接目前 `data/tasks.py` 中的推荐专属逻辑；`experiments` 承接运行生命周期，`core` 只保留它依赖的公共协议与轻量工具。模块按有验收依据的实现逐个建立，不一次生成空壳。

CLI/API → 配方和实验 → 抽象协议 → 具体适配器。具体组件可以依赖公共类型与 Runtime；`core` 不能反向依赖推荐任务名称。注册表负责从名称找到组件，而不是通过 `eval` 或任意 YAML Python 对象构造执行代码。

### 2.3 v0.3.0 开发版的模型扩展边界

```text
ModelSpec → ModelLoader → 基础 causal LM 与 tokenizer
                              ↓
                     任务按需扩展词表
                              ↓
                   FullFineTuning 或 LoRA
                              ↓
               fit_encoded → 保存 → 离线重载
                              ↓
                  统一生成 → 任务解码与评分
```

| 扩展位置 | 已有约定 | 验收入口 |
|---|---|---|
| [模型](../../src/minillmlab/models/loader.py) | 配置只存路径或可序列化的构建参数。执行时通过 HF Auto 类加载。自定义架构需在 Python 中显式注册，配置不能指定可执行代码 | [构建、梯度与新进程重载](../../tests/test_models.py) |
| [参数适配](../../src/minillmlab/adaptation/lora.py) | 先扩词表，再向物理层注入 LoRA。SID 任务提供目标行编号，PEFT 只训练这些行及低秩矩阵。输入输出权重共享时只训练一份 | [冻结范围、参数分组和保存](../../tests/test_adaptation.py) |
| [推理](../../src/minillmlab/inference/generation.py) | 通用入口处理左补齐、贪心或 beam 生成和缓存能力。推荐包提供合法前缀、候选排序和完整 SID 校验 | [缓存开关和多束解码](../../tests/test_inference.py) |
| [检查点](../../src/minillmlab/training/checkpoint.py) | 推理格式 v2 递归记录基础模型、词表和适配器文件的校验值。兼容格式 v1，支持无原模型目录的重载 | [两任务组合测试](../../tests/test_model_integration.py) |

**循环模型的职责划分**　[looped_qwen2](../../src/minillmlab/models/looped.py) 只注册一个物理层，按固定的 `num_loops` 在前向中重复调用。训练器无须识别循环。共享权重只统计一次，梯度应等于同初值展开模型对应各层梯度之和。这个模型用于验证扩展性，显式禁用 KV 缓存。框架的交互 Loop 继续表示与工具或环境之间的多步反馈。

**v0.8.0 实验计划**　将权重共享原理放在 Foundations，深度预算放在 Reasoning，延迟、吞吐与内存测量放在 Efficiency。先固定宽度、数据和序列长度，对照两层独立权重、两层重复两次、四层独立权重，分别观察相同参数量和相近执行深度下的效果。后续对接受过可变深度训练的同一检查点，在验证集上比较不同循环次数。记录实际层调用次数，分别汇总各深度的多种子结果。缓存启用前，按循环轮次和层区分缓存位置，并核对逐 Token 输出与 beam 重排。正式推荐评估继续采用完整 SID 的 HR@10 与 NDCG@10。

## 3. 组件与数据契约

| 对象 | 建议接口 | 必须明确的语义 |
|---|---|---|
| DatasetBuilder | build / split | 可切分或扩增样本，保存来源与对应关系 |
| Transformer | fit / transform | 只在获准训练范围拟合；默认保持样本对应关系 |
| Estimator | fit / predict | 对用户提供训练和预测入口 |
| Generator | generate / stream | 生成结果、结束原因、使用预算 |
| Policy / Environment | act / reset / step | 动作、观察、奖励、终止与截断 |
| Evaluator | evaluate | 指标定义、方向、逐样本结果与协议版本 |
| Experiment / Search | validate / run / fit | 执行生命周期与候选比较 |

统一约定：

- 构造时只保存参数，不下载或加载模型；检查静态配置后再分配设备资源。
- 支持 get_params、set_params、嵌套参数和 clone。clone 产生未训练实例，不能共享可变模型、优化器或已拟合变换状态。
- fit 默认重新训练；warm_start 和 resume 具有单独、明确的状态语义。
- 训练、验证、预测共享已拟合的数据变换。验证数据经过 transform，不能重新 fit。
- 扩增监督样本属于 DatasetBuilder，保留来源 ID；预测阶段不自动执行训练样本扩增。
- 模型实例与参数描述分离，通过 RunContext 获取已解析的执行环境。
- 每个组件声明接受及产出的数据类型、必要模型能力、支持的后端、版本与测试证据。

数据类型至少区分 SupervisedExample、PreferenceExample、Trajectory、RecommendationExample 和 GenerationResult。类型转换显式实现，不以一个无约束字典承载全部语义。

数据访问按协议区分训练交互、验证标签、测试标签和预测时可用的公开目录。可用目录不等于测试答案；推荐时间切分还需要检查目录及特征的可用时间。缓存身份包含数据范围、参数、模型或 tokenizer 版本，避免不同切分共享错误的拟合结果。

### 3.1 统一参数接口与状态分离

下面是目标 API 的契约示意，省略实现与具体类型导入：

```python
class Component:
    def get_params(self, deep: bool = True) -> dict: ...
    def set_params(self, **params) -> "Component": ...
    def clone(self) -> "Component": ...
    def describe(self) -> "ComponentSpec": ...

class Transformer(Component):
    def fit(self, training_data: "DatasetView", *, context: "FitContext") -> "Transformer": ...
    def transform(self, data: "DatasetView", *, context: "TransformContext") -> "DatasetView": ...

class Estimator(Component):
    def fit(self, training_data: "DatasetView", *,
            validation_data: "DatasetView | None", context: "RunContext") -> "Estimator": ...
    def predict(self, inputs: "PredictionInputs", *,
                context: "RunContext") -> "PredictionBatch": ...

class Generator(Component):
    def generate(self, requests: "GenerationBatch", *,
                 decoding: "DecodingConfig", context: "RunContext") -> "GenerationResult": ...
```

`Transformer`、`Estimator`、`Generator` 是按组件职责定义的可组合协议。各组件只实现与自身能力相关的接口，例如 BM25 查询器提供检索接口，奖励模型提供评分接口。

| 操作 | 语义 |
|---|---|
| 构造组件 | 只保存配置；不加载权重、不分配显存、不启动进程 |
| `get_params(deep=True)` | 导出可序列化构造参数；嵌套字段使用 `estimator__adapter__rank` 风格 |
| `set_params` | 校验已知字段；已拟合对象的结构／训练参数变更需要先 clone，避免状态失配 |
| `clone` | 递归复制配置，创建未拟合组件；只读模型文件可复用，可变内存对象不共享 |
| `fit` | 按配置和 seed 从声明的基础模型重新初始化，不隐式接着上次训练 |
| `resume` | Experiment 的显式恢复操作，恢复范围由 checkpoint schema 决定 |
| 继续微调 | 从推理 checkpoint 新建实验，记录父实验；不称为精确恢复 |
| `save/load` | 区分组件拟合状态、推理模型产物和可恢复训练状态 |

首版不提供含糊的 `warm_start=True`。学习后的状态采用独立 `FittedState`；可公开 `model_`、`tokenizer_` 等只读检查属性，但这些对象不进入构造参数或 `clone`。

`RunContext` 包含运行身份、已解析 Runtime、随机数源、预算计数器、ArtifactStore、事件写入器和取消信号；训练上下文不持有测试集标签。相同进程的多次运行必须清理各自的资源和共享库状态。

### 3.2 数据结构、张量和监督合同

| 数据对象 | 必填语义 | 检查重点 |
|---|---|---|
| `DatasetView` | 数据版本、split、schema、样本 ID、可访问字段 | 标识稳定、角色只读、来源可追溯 |
| `SupervisedExample` | `sample_id`、输入消息／提示、目标文本、任务、来源 | prompt 与 target 分离；模板版本固定 |
| `PreferenceExample` | `sample_id`、prompt、chosen、rejected、标注来源 | 两条响应共享 prompt；标注标准一致 |
| `RecommendationExample` | 用户历史、目标商品、时间边界、catalog 版本 | 预测输入不包含目标；SID 碰撞显式记录 |
| `GenerationRequest` | 输入、可选约束、停止条件、最大生成预算 | 预算和解码参数不是隐藏的模型全局变量 |
| `GenerationResult` | 输出 token、结束原因、实际 token 数、可选 logprob | EOS、长度截断、错误和取消可区分 |
| `Trajectory` | episode、各步观察／动作／奖励、终止与截断、policy 版本 | 时间顺序和奖励归属明确 |
| `PredictionBatch` | 样本 ID、预测、候选、错误状态与协议身份 | 数量／顺序／重复检查；缺失不自动填零 |

张量结构由引擎适配器创建。PyTorch SFT 的共同合同：

| 张量 | 形状与含义 |
|---|---|
| `input_ids` | `[batch_size, sequence_length]`，token ID |
| `attention_mask` | 同形状，标记真实 token 与 padding；因果可见性由模型／attention 处理 |
| `labels` | 同形状，只在监督位置保存目标 token ID；非监督位置为 `-100` |
| `loss_weights` | 可选同形状浮点权重；任务权重、SID 权重和有效位置合成 |
| `position_ids` | 可选同形状；左侧 padding、缓存或 packing 时需定义位置语义 |
| `sample_ids/source_ids` | 保留逻辑样本与原始样本的对应关系，不依赖 tensor 行号代替身份 |

例如原始序列为 `[提示1, 提示2, 目标1, 目标2, EOS]`，labels 为 `[-100, -100, 目标1, 目标2, EOS]`。因果语言模型用前一位置的 logits 预测后一位置的 label；loss 只能 shift 一次。被 mask 的 prompt 不参与目标损失，但仍作为上下文参与前向计算。

packing 必须额外声明样本边界、跨样本 attention 是否隔离及 position 重置规则；首版先使用未 packing 的可核验路径。

### 3.3 Pipeline 的训练、验证与预测路由

```text
源数据 → 按时间／实体切分 → train / validation / test

train → DatasetBuilder(train) → Pipeline.fit
                                 ├── Transformer.fit_transform(train examples)
                                 └── Estimator.fit

validation → DatasetBuilder(validation) → 同一已拟合Transformer.transform → 验证
test inputs → DatasetBuilder(predict) → 同一已拟合Transformer.transform → 预测
test labels ─────────────────────────────────────────────────────→ Evaluator
```

必须先切分原始样本，再生成训练扩增；同一来源产生的标题／SID 多任务样本不能跨越切分边界。`DatasetBuilder.build(split, purpose)` 显式决定训练监督、验证监督或预测输入，禁止把训练扩增自动套到预测集。

Pipeline 按顺序处理 train 和 validation：每个需要学习的 Transformer 只在当前 train 输出上 fit，再将同一状态用于两个分支；最后把变换后的 validation 显式交给 Estimator。`fit_transform` 可以由 `fit + transform` 默认实现，不能额外访问其它 split。Builder 使用的已训练 SID 码本／目录等作为独立、带拟合范围指纹的数据资产提供；Builder 自身不暗中训练它们。

Transformer 默认保持样本身份与条数；过滤、重排、聚合和一对多变换必须声明输出身份映射，放入对应的 Builder/Selector 合同。预测编码可以做 tokenization 和截断，但不能借目标标签决定保留哪些历史。

推荐 catalog、SID codebook 和检索文档库的可见范围由任务协议声明。用全部商品的内容做无监督 SID 编码，可能属于允许的 transductive 设置；必须标注，不能暗称只使用了训练商品。禁止使用未来交互、测试答案或目标驱动筛选生成输入特征。

### 3.4 训练执行器与目标函数

用户层可以统一使用 `fit`，内部按 `training.runner` 选择执行器：

| 执行器 | 输入与流程 | 必须检查的专属语义 |
|---|---|---|
| `SFTRunner` | 监督 batch → forward → token loss → backward/update | mask、shift、权重、梯度累积、可训练参数 |
| `DPORunner` | 偏好对 → policy/reference logprob → preference loss | 相同 tokenizer、响应 mask、reference 冻结、beta 与长度聚合定义 |
| `RolloutPolicyRunner` | prompt → 生成组 → 奖励 → 优势 → policy update | prompt/group 身份、旧策略 logprob、KL/reference、奖励标准化、生成预算 |
| `AgentRunner` | observation → action/tool → next observation/reward | 多步轨迹、动作合法性、终止／截断、环境 seed、可重放性 |

GRPO 可从单步可验证奖励任务开始，不必先建设多工具 Agent。DPO 是离线偏好优化，不需要伪造环境交互。PPO 的 value model、GAE 和 rollout 存储单独扩展，不混入首版 SFT。

加权 SFT 目标明确为：

```text
有效监督权重 = 是否为监督位置 × 任务权重 × SID位置权重
损失分子 = Σ(有效监督权重 × token交叉熵)
损失分母 = Σ有效监督权重
```

目标 `LossResult` 返回可求梯度的分子、归一化质量和诊断统计，由执行器规定跨 microbatch 如何汇总。当前 `weighted_token_loss` 是“每个 microbatch 的加权平均再按累积步数平均”；这不一定等于“整个有效 batch 按监督权重平均”。迁移时保留 `normalization: microbatch_mean` 的历史配方；新加 `effective_batch_weighted_mean` 必须另设协议版本和独立梯度测试，不悄悄改变既有结论。

无有效监督 token 的样本／batch 在数据检查阶段报告；不能靠 clamp 隐藏整批无监督。GRPO 的组内奖励方差为零时，优势处理方式必须明确并保证无 NaN；reference-free 变体作为独立配置，不能省略 reference 后仍声称与同名标准方法完全等价。

## 4. Runtime：将引擎、设备与执行精度分开

| 维度 | 定义 | 示例 |
|---|---|---|
| engine | 张量及执行生态 | torch、mlx |
| device | 引擎内的执行设备 | torch 的 cpu、mps、cuda:0 |
| precision | 浮点计算策略 | float32、mixed_float16、mixed_bfloat16 |
| quantization | 独立的模型表示及量化方法 | 无量化、指定后端的量化格式 |
| strategy | 执行拓扑 | single_device；后续独立增加分布式策略 |

MPS 是 PyTorch 在 Apple GPU 上的执行路径，不与 MLX 混为同一引擎。MLX 使用自身的设备、张量和缓存对象；它是可选的 Apple 优化适配，不成为核心训练和测试的必需依赖。

目标配置示例如下，仅用于说明未来 schema，不能直接交给当前 CLI：

```yaml
runtime:
  engine: torch
  device: cpu
  precision: float32
  attention: eager
  strategy: single_device
```

同一配方切换 MPS 时将 device 改为 mps，切换 NVIDIA GPU 时改为 cuda:0。基础验收固定 float32 和已支持的 attention 实现。确认兼容后，可单独试验混合精度或加速实现，不将设备切换与算法、数据预算变化捆绑。

### 4.1 设备解析和失败规则

1. 校验配置字段及已知组件组合。
2. 探测引擎、设备、版本及模型相关能力；重型训练前用有界的小算例补充算子验证。
3. 解析设备；torch 的 auto 按满足当前配方能力要求的 CUDA → MPS → CPU 选择，记录候选排除原因及最终选择。
4. 在设备确定后解析和校验 precision、attention、量化与训练方式。
5. 输出完整生效配置，再加载权重、建立优化器和执行任务。

用户显式指定 cuda:0、mps 或计算精度时，不可静默切换设备或精度。auto 允许在执行前选择兼容设备，不允许执行过程中因错误或 OOM 自动换设备、缩小 batch 或缩短输入。用户修改配置后建立新实验；恢复必须满足原实验的兼容约束。

CPU 与 MPS 保留当前 float32 基线。CUDA 先验收 float32，再按实际 GPU、操作及依赖验证 mixed_float16 / mixed_bfloat16。低精度训练需要正确处理 autocast、必要的梯度缩放与溢出行为，不能简单把模型参数全部转换为低精度。硬件“支持某 dtype”不等于整条训练链路已验证。

对 CUDA 可见设备使用逻辑编号，记录 CUDA_VISIBLE_DEVICES 对应的可见范围、实际 GPU 标识和型号；仅设置 cuda:1 字符串而未验证模型、batch 和计时使用的设备，不算通过。

### 4.2 公共 Runtime 职责

- 设备放置、批数据递归迁移、执行精度及引擎上下文。
- 前向、后向和生成所需的能力协商；运行后端错误保留原始信息。
- 设置和记录随机种子、数值确定性策略，不能承诺所有后端逐位一致。
- 对目标设备同步计时；CUDA 分配与峰值统计按选中的设备处理。
- 资源测量、清理、checkpoint 装载和能力清单。

业务组件不散落 .cuda() 或 MPS 专属操作。CPU 算法、索引和数据准备可以使用其自然设备，但必须在协议中声明；GPU 验收要求声明为 GPU 执行的模型计算确实在目标设备上，不将 CPU 数据处理误报为设备回退。

### 4.3 硬件特有组件

基础任务使用三类设备都有实现且已验证的通用路径。FlashAttention、特定量化实现、融合优化器等作为具有明确要求的可选组件。

能力判定至少包含 engine、device、实际硬件、依赖版本、模型结构、precision 和操作类型。非法组合必须给出缺失能力及可行配置。不能仅凭安装了 bitsandbytes 或某个 CUDA 扩展就宣称 GPU 链路可运行。

同一可选功能可有参考实现与加速实现，需校验语义关系；不能将参考实现的速度视为加速实现的硬件测量结果。

### 4.4 CapabilitySpec 与组合校验

组件描述至少包含：

```text
component_id / implementation_version / config_schema_version
input_schema / output_schema / required_model_capabilities
supported_engines / device_constraints / dtype_constraints
supports_fit / supports_generate / supports_resume
requires_optional_packages / incompatible_components
validation_evidence: supported_tuple → test_suite / hardware / evidence_version
```

兼容能力是一个组合，例如“torch + CUDA + 特定 GPU + bf16 + LoRA + 新增词表”，不能把若干单项支持取并集后推断组合已支持。

校验分四步：静态字段与类型 → 已知组合规则 → 安装环境与设备探针 → 模型配置及必要的小规模执行。模型配置可以先于权重读取；必须加载模型才能判断的能力，明确标为延迟检查，并在创建优化器或开始正式训练前完成。

错误报告包含 `config_path`、请求值、违反的能力、证据和可行替代配置。未知字段直接报错，避免拼写错误被忽略。`--dry-run` 只做无资源分配的静态解析；`doctor/check --probe` 执行声明过的有界探针，二者不能混为一谈。

### 4.5 重点组合的初始支持规则

| 组合 | 设计策略 | 验收条件 |
|---|---|---|
| torch + CPU/MPS + FP32 + eager/SDPA | 通用参考路径 | 前后向、参数更新、保存重载与生成 |
| torch + CUDA + FP32 | CUDA 基础路径 | 指定可见设备、数值对照、完整 tiny 链路 |
| torch + CUDA + FP16/BF16 | AMP 路径；FP32 参数 | scaler／溢出、真实更新、checkpoint、指定 GPU 能力 |
| 全参数训练 + 新增 SID | 继承现有逻辑 | 基础行初始化保留、新行确实更新、tokenizer 一同保存 |
| LoRA + 新增 SID | Adapter 显式管理新增 embedding/lm_head 的训练和保存 | 仅新增行可训练，或显式接受整层训练；检查冻结范围、共享权重和恢复 |
| 量化 + LoRA + 新增 SID | 初始不开放任意组合 | 针对具体量化器定义 resize 顺序和浮点 embedding 策略，再单独验收 |
| FlashAttention 2 | 独立可选实现；当前 CLI 尚不支持 | 扩展包、GPU、dtype、head size、mask、缓存及模型联合检查 |
| 推测解码 | draft/target 组合组件 | token 空间兼容、接收／拒绝算法、概率修正、EOS 与预算正确 |
| 跨 PyTorch/MLX checkpoint | 显式转换能力 | 权重映射、tokenizer、数值与质量验证；不共享优化器或 KV cache |

对新增 SID 的 LoRA，不默认“冻结全部 embedding”：这样可能让新 token 无法学到表示。也不默认把整个大 embedding 层解冻而仍宣称是纯 LoRA 成本。配方记录 LoRA 参数、新增行参数、其它解冻参数和总可训练参数数量。

SDPA 是 PyTorch 的调度接口，底层可能选用不同 kernel；`attention: sdpa` 不等于已经使用外部 `flash_attention_2` 实现。性能结果应记录可观测的实际路径，无法确认时不写成 FlashAttention 实测。

### 4.6 跨引擎边界与回退

PyTorch 和 MLX 共享数据 schema、模型／适配配置语义、任务协议和评估结果；各自拥有张量、梯度、优化器、量化表示、编译缓存和生成缓存。算法有多引擎实现时，应复用目标的数学定义与验收数据，不要求共用一个后向循环。

设备 `auto` 只在所选引擎内解析；不从 torch 自动换到 MLX。已经开始执行后不自动换设备、改变 batch、缩短序列或减少 beam。OOM 建议作为下一次实验的显式配置变更；失败 trial 的实际花费仍进入搜索预算。

## 5. Track 与学习路线

| Track | 组件候选 | 起始配方 |
|---|---|---|
| Foundations & Adaptation | 小型 Transformer、SFT、全参数微调、LoRA | 固定样本与预算比较全参数和 LoRA |
| Generative Efficiency | 量化、KV / 前缀缓存、推测解码、蒸馏 | 相同输入和生成协议下比较质量、耗时、内存 |
| Decision & RL | Bandit、奖励模型、DPO、GRPO；后续 PPO | 偏好对学习，再增加可验证奖励任务 |
| Retrieval & Memory | BM25、向量召回、混合检索、重排、RAG | 本地资料问答和引用评估 |
| Generative Rec-Agent | SID、标题对齐、目录解码、推荐环境和工具 | 当前推荐实验，再扩展交互 |
| Reasoning & Test-time Compute | 自一致性、Best-of-N、验证器、搜索、Looped Transformer | 分别控制生成长度和内部计算深度 |

这些为候选建设内容，不是已有支持清单。每个方法配套 explain、inspect、run：公式与例子、张量及 mask 检查、可复现基线及消融。

配方具有 tiny、local、full 三种规模：tiny 用小模型检查机制；local 用真实小模型完成本地实验；full 声明更高硬件要求。规模是独立维度，CPU 不只支持假实现，CUDA 也能执行 tiny 配方；模型能否运行还取决于实际资源及方法能力。

### 5.1 方法落实为哪些组件

下表是建设清单，除特别注明外均为目标能力。优先级表示依赖顺序，不承诺同时实现。

| Track | 方法与归属组件 | 首个对照实验 | 主要验收产物 | 优先级 |
|---|---|---|---|---|
| Foundations & Adaptation | causal LM、SFT、`FullFineTuning`、`LoRA` | 全参数 vs LoRA，固定样本与更新预算 | mask、梯度、可训练参数、验证损失、生成质量 | 首版 |
| Foundations & Adaptation | 普通文本任务、可配置 tokenizer、目标构造 | 同一 SFT 组件用于文本与推荐 | 两个 tiny 配方、相同接口和产物 schema | 首版 |
| Generative Rec-Agent | SID tokenizer、catalog、标题任务、目录 decoder | 主任务 vs 辅助任务；复用已有两种预算 | HR/NDCG、SID 碰撞、实际曝光、共同样本统计 | 已有基础，首版适配 |
| Generative Rec-Agent | item retriever、recommendation environment、tool policy | 一次推荐 vs 多步检索／澄清 | 轨迹、任务成功率、奖励和调用预算 | 后续 |
| Retrieval & Memory | BM25、dense retriever、hybrid fusion、reranker | 关键词召回 vs 向量召回，再固定候选做重排 | Recall@K、MRR/NDCG、索引指纹、延迟 | 第二批 |
| Retrieval & Memory | chunker、RAG prompt、citation evaluator、memory store | 无检索 vs RAG；固定生成器 | 答案正确率、引用准确性、文档可见范围 | 第二批 |
| Decision & RL | preference builder、DPO objective、reference policy | SFT vs DPO，验证偏好与独立任务质量 | 偏好对 logprob、冻结验证、质量／KL 诊断 | 第二批 |
| Decision & RL | reward function、rollout、GRPO objective | 固定 prompt 与生成 token 预算的可验证奖励任务 | 组内奖励、优势、成功率、独立评估 | 后续 |
| Decision & RL | contextual bandit；后续 PPO/value model | 有已知最优策略的小型环境 | regret、奖励曲线、策略更新与 replay | 后续 |
| Generative Efficiency | KV/prefix cache、prefill/decode profiler | 同权重、相同请求的缓存冷／暖对照 | 缓存正确性、首 token 延迟、吞吐、内存 | 第二批 |
| Generative Efficiency | quantizer、量化感知 loader、后端 kernel | FP32／低精度／量化的质量与成本比较 | 量化元数据、误差、任务质量与实测成本 | 后续，按后端开放 |
| Generative Efficiency | speculative decoder、draft/target、distillation | 标准解码 vs 推测解码；教师 vs 学生 | 接收率、分布正确性、token预算、质量和速度 | 后续 |
| Reasoning & Test-time Compute | sampler、Best-of-N、self-consistency、verifier | 同一总生成预算下比较选择策略 | 正确率、pass@K 定义、总 token、验证器花费 | 后续 |

LoRA、检索器、解码器可以被多个 Track 复用。GRPO 不放在某个 Track 内单独复制一套训练与保存系统。Reasoning 的 verifier 必须与测试答案隔离，评估器不作为生成过程可随意调用的工具。

### 5.2 能力开放与规模

每个组件分别展示 `planned / experimental / validated / deprecated`，每个后端组合再展示验证状态。同一 LoRA 实现在 CPU/MPS 已验证、CUDA 待验证是合法状态；不使用一个全局“支持 GPU”覆盖所有组合。

| Profile | 数据与模型 | 用途 | 可得结论 |
|---|---|---|---|
| `tiny` | 本地生成的小模型和固定小样本，无需联网下载 | 合同、数学机制、保存恢复 | 正确性与链路成立 |
| `local` | 已缓存的小型真实模型，明确本机资源预算 | 个人学习、受控小实验 | 当前数据／预算下的质量与成本 |
| `full` | 固定正式数据、多 seed、较完整预算 | 正式比较和结果复核 | 明确范围内的效果结论 |

各 profile 的模型大小、batch、长度和更新数必须展开到生效配置；不能仅记录一个 `local` 字符串。CPU 跑不动某个 local 配方时，用户可以显式选择 tiny，不由框架自动更改实验。

### 5.3 学习材料合同

每个 Track 的材料按依赖推进：基础张量和监督 → 最小方法 → 对照实验 → 代价与限制。每个学习单元独立包含前置知识、一个小例子、可运行命令、预期产物、`inspect` 输出说明和自检题。

先解释 `batch_size/sequence_length/hidden_size`、因果 mask、padding mask、labels 与监督位置，再进入 SFT、LoRA、缓存和 RL。个人学习顺序可以从 Transformer/SASRec 基础衔接现有生成式推荐；进阶算法不依赖“已经默认理解前面所有概念”。

目标入口 `explain / inspect / run` 分别对应文档、可核验的结构检查和真实执行。`inspect` 展示参数分组、样本变换和 token mask 等确定性信息；推断性解释不冒充模型内部真实推理过程。

## 6. 搜索、比较和产物

BudgetedSearch 初期提供网格和随机搜索，使用嵌套参数路径；默认单设备一次运行一个 trial，避免多个模型同时占用同一设备。不同设备并发需要后续资源调度支持，不由 n_jobs 自动开启。

每个 trial 从独立初始化开始，只使用验证集选择参数；最终测试集在选择完成后评估。设备切换复用配方和协议，具体试验参数由生效配置记录。预算区分更新次数、主任务曝光、输入或监督 token、生成 token 和墙钟时间，注明主对齐维度及不能同时对齐的量。

运行状态至少包括 pending、running、completed、failed、cancelled、interrupted。只有产物完整且核验通过才进入 completed 和结果排名；缺失指标、NaN、截断预测不得自动补零。中断与恢复写入独立事件，保持已有完整产物可追溯。

产物记录包括：schema 版本、生效配置、组件版本、源码与数据指纹、样本 ID、模型及 tokenizer 身份、实际训练预算、逐样本预测或轨迹、指标、硬件与执行环境。checkpoint 区分：

- 推理产物：模型、适配器、词表及依赖；支持的同格式 PyTorch 权重通过目标设备装载进行跨设备验收。
- 恢复产物：额外包含优化器、调度器、随机数、数据迭代位置及必要的梯度缩放状态；首期以已验收的同后端恢复为保证范围。

跨设备加载权重并继续微调，不自动等同于逐步等价的精确恢复。MLX 与 PyTorch、不同量化格式之间需要显式转换和验证，不能默认共享优化器或缓存状态。

测量分别记录 CPU 进程 RSS、MPS 当前和驱动分配、CUDA 当前与峰值分配/保留等；分清 CPU 内存和设备内存，不能求和冒充统一内存峰值。计时分模型加载、prefill、decode、训练，记录预热、同步、batch、精度、缓存冷暖、硬件及依赖。资源数字仅在明确测量口径下比较。

### 6.1 评估协议与可比较性

定义 `EvaluationProtocol`：任务版本、数据切分、样本选择与顺序、目标定义、模板、catalog／语料版本、候选过滤、解码预算、指标版本、聚合方式。每次比较显式声明 `comparison_axes`，例如本轮允许变化的是 adapter，而不是偷偷同时改变数据、设备和 beam。

框架同时保存完整协议指纹与比较约束指纹：前者识别完整实验条件；后者排除本轮预先声明的变化轴后检查其它条件。若 decoder 正是被比较的对象，不机械要求 decoder 配置完全相同，但必须声明共同的质量指标与资源预算。

| 实验类型 | 质量指标与分母 | 必须并列的成本／诊断 |
|---|---|---|
| 普通文本 SFT | 验证 token NLL；perplexity 用全体有效 token 的总 NLL / token数再取 exp；任务正确率独立定义 | 输入／监督 token、训练耗时、内存；tokenizer 不同的 PPL 不直接排序 |
| 生成式推荐 | HR@K、NDCG@K，按共同预测样本计；完整 SID 或 item 口径预先确定 | 候选合法率、目录覆盖、命中集中、SID 碰撞、解码成本 |
| 检索／RAG | Recall@K、MRR、任务答案正确率、引用准确性 | 检索和生成分别计时、索引大小、上下文 token |
| 偏好与策略优化 | held-out preference accuracy、独立任务质量／成功率 | reward、KL 作为诊断；环境步数、生成 token、reference 花费 |
| 推理时计算 | exact match／任务成功率，pass@K 的估计方法单列 | 所有候选和 verifier 的总 token、模型调用数、时间 |

单个相关目标的推荐口径：

```text
HR@K = 前K个预测中包含目标的样本数 / 参与评估的样本总数
NDCG@K = Σ[目标排名不超过K时的 1/log2(目标排名+1)] / 样本总数
候选合法率 = 合法候选数 / 实际输出候选总数
```

SID 命中不等于碰撞组内商品精确命中。不同 task 输出指标不能拼成一个无解释的“总分”；需要综合目标时显式声明权重、归一化与约束。

预测缺失或非法必须按协议处理：一般模型链路的正式比较拒绝残缺产物；环境任务可以把失败 episode 定义为任务失败，但分母必须包含它，并另报失败类型。不能通过删掉失败样本提高成功率。

按配方／组件组合分组，在同一表中并列设备、样本量、质量、耗时和内存口径；多个 seed 展示均值与样本标准差。统计区间注明重采样单位；存在同用户多行或同 episode 多步相关性时，不能默认把每行视为独立样本。固定共同样本做配对比较；只取交集属于另一种明确标注的诊断，不替代原完整测试结论。

### 6.2 BudgetedSearch 的精确定义

首版采用 grid/random search，串行执行，搜索空间允许条件参数，例如仅在 `adapter=lora` 时出现 rank。非法组合在 trial 启动前拒绝并记录原因，不占训练预算，但保留配置校验统计。

```text
固定数据与验证协议
    → 生成候选配置
    → clone 配方中的可变组件
    → 选择已声明的初始化／seed方案
    → 用train拟合，validation选择checkpoint并计算选择指标
    → 汇总验证结果与实际花费
    → 冻结最佳配置及选择规则
    → 执行约定的最终训练与独立test评估
```

| 项目 | 规则 |
|---|---|
| 选择指标 | 显式指定名称、方向、聚合 seed 方法；不隐式使用第一个 metric |
| 质量与成本 | 先满足资源约束再选验证质量，或输出 Pareto 集；不能事后任意挑“最好” |
| 平局 | 预先规定次级指标和稳定的最终顺序 |
| 随机性 | 数据 seed、模型 seed、搜索 seed、采样 seed 分开；共享只读初始权重允许，共享可变模型不允许 |
| 拟合状态 | 与 trial 配置相关的 Transformer、adapter、optimizer、缓存状态各自隔离 |
| 总预算 | `max_trials`、单 trial 限额、全局训练时间／token 限额分别记录 |
| 失败／剪枝 | 有限重试只针对声明过的暂态故障；失败不补零；剪枝单列，不作为完整质量结果排名 |
| 测试访问 | Search API 不接收 test labels；由最终评估流程打开 |
| 最终模型 | 默认使用选定配方的 train-only 训练／选定 checkpoint；train+validation 重训需另设固定训练预算 |

预算字段至少包括 `optimizer_updates`、`sample_exposures_by_task`、`input_tokens`、`supervised_tokens`、`generated_tokens`、`environment_steps`、`model_calls` 和各阶段墙钟时间。明确本轮主要对齐哪一项；相同更新次数不保证相同训练 token，相同主任务曝光不保证相同总计算量。

墙钟限额属于可观测的近似上限：允许当前不可中断操作完成，并记录 overshoot。恢复 trial 时已消耗预算不能清零。`refit=True` 的行为与花费单独计入，不能隐藏在搜索耗时之外。

### 6.3 Experiment 状态、发布和失败

目标状态机：

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: 校验及资源准备通过
    pending --> failed: 配置或能力不满足
    running --> finalizing: 执行结束
    finalizing --> completed: 产物校验与发布成功
    running --> failed: 执行错误
    finalizing --> failed: 发布校验失败
    running --> cancelled: 用户取消
    running --> interrupted: 进程或主机中断
```

Run 表示同一逻辑实验，attempt 表示一次执行。恢复创建新的 attempt，记录 `resumed_from` 和已消费预算，保留旧事件；不把旧失败清单改成“从未失败过”。当前清单使用 `status: complete`；未来读取适配器将其映射为 `completed`，旧文件不原地重写。

仅持有运行目录锁的进程可以写入同一 attempt。预测、指标和 checkpoint 先写临时位置，检查数量、checksum、有限值和引用一致性；同一文件系统内使用原子 rename 发布，最后提交完整 manifest。单个 JSON 的原子替换不等于多文件实验已经原子发布。

普通异常写入错误类型、执行阶段、已解析 Runtime、预算进度和日志引用。崩溃来不及写 manifest 时，下一次显式检查结合进程锁和事件发现中断；不能只因为“日志一段时间没变化”就判定已死。未完成产物默认不参与 `compare/search` 排名，可单独查看诊断。

建议的目标产物布局：

```text
outputs/<experiment_id>/
├── requested.yaml
├── resolved.yaml
├── manifest.json
├── events.jsonl
├── data_manifest.json
├── component_manifest.json
├── attempts/<attempt_id>/
│   ├── runtime.json
│   ├── progress.json
│   ├── logs/
│   ├── checkpoints/<optimizer_step>/
│   └── evaluation/<evaluation_id>/
│       ├── predictions.jsonl
│       ├── metrics.json
│       └── manifest.json
└── report.md
```

当前目录结构通过 LegacyArtifactReader 读取，保留 `training_manifest.json/evaluation_manifest.json` 及历史 hash。新的 manifest 同时记录数据、代码与未提交源码指纹、模型 revision、本地文件 checksum、tokenizer、模板、组件版本、量化／适配器身份和硬件环境。证据较多时使用外部文件引用和 checksum，避免把权重塞进元数据。

### 6.4 Checkpoint 与恢复语义

| 产物 | 包含内容 | 承诺 |
|---|---|---|
| 推理 bundle | 基础模型身份或权重、adapter、词表扩展、tokenizer、生成配置 | 在已声明兼容的目标后端重载并生成 |
| 可恢复 checkpoint | 以上内容 + optimizer、scheduler、AMP scaler、各 RNG、sampler/迭代位置、步数和预算 | 满足恢复约束时继续同一训练 |
| 转换 bundle | 转换器版本、来源／目标格式、校验结果 | 只承诺转换范围内的推理／继续微调，不继承精确恢复保证 |

首版仅在 optimizer update 边界保存恢复点，避免必须序列化未提交的累积梯度。恢复校验模型结构、词表、数据顺序、优化器、scheduler、seed状态、精度和后端；不兼容时建议新建实验，不能默默丢弃部分状态。

等价性分级：同 CPU 确定性 tiny 流程检查连续 N 步与 K 步保存后恢复到 N 步的参数、学习率、样本序列一致；MPS/CUDA 按实际确定性和容差声明；跨设备只加载权重默认属于新实验。RL 环境不可重放时，必须保存环境状态或仅允许从已完成 episode/rollout 边界继续，并降低恢复保证。

### 6.5 缓存与资源测量

缓存分为不可变下载缓存、已拟合数据变换缓存、检索索引缓存和推理 KV/prefix 缓存，分别管理，避免一个全局 cache key 混用。

| 缓存 | 身份至少覆盖 | 禁止复用条件 |
|---|---|---|
| 数据变换／编码 | 数据范围与切分、组件参数、拟合状态指纹、tokenizer／模板、截断策略 | trial 改了拟合参数或词表 |
| SID／检索索引 | 语料可见范围、embedding 模型、chunking、归一化、训练码本 | 模型／目录／时间边界变化 |
| KV／prefix | 模型与 adapter 权重身份、输入 token 前缀、位置与 mask、attention、dtype、引擎和布局 | 权重更新、prefix 不同、位置或数值路径不兼容 |

相同提示词文本但 tokenizer 或 adapter 不同，不能共享 KV cache。训练产生的带梯度缓存不作为普通推理缓存复用。缓存命中率、冷／暖状态和驱逐策略进入性能报告。

性能基准固定输入长度、输出长度／停止协议、batch、beam、精度、预热次数与重复次数。分别报告加载时间、prefill、decode、首 token 延迟、吞吐和可用的 p50/p95；当前 runner 只有 batch decode 时间，不能从该值倒推出首 token 延迟。CUDA 计时同步指定卡；MPS 当前分配不能标成峰值。

## 7. 测试套件与验收

| 套件 | 关键断言 |
|---|---|
| contracts | 参数读写、clone 隔离、fit 语义、组件能力、非法组合提前失败 |
| data_pipeline | 验证集 transform 路由、禁止泄漏、扩增来源、缓存隔离 |
| algorithms | 独立手算 loss / 梯度、mask、冻结参数、SID 新增参数更新 |
| search | trial 独立初始化、仅验证集选参、预算、失败及不可比较结果处理 |
| lifecycle | 原子发布、保存加载、新进程恢复、中断、残缺产物拒绝 |
| integration | 普通文本与推荐两条 tiny 端到端流程 |
| runtimes | CPU / MPS / CUDA 真机计算及能力验证，后续加入 MLX |
| packaging | 干净 wheel 安装、包内资源、CLI 与 API、可选依赖缺失 |

设计 check_component 和 check_recipe 公共验收入口，按 transformer、estimator、generator、可恢复训练等契约选择检查集，不强迫每个组件具备全部接口。

### 7.1 跨设备验收矩阵

| 检查 | CPU | MPS | CUDA |
|---|---|---|---|
| 设备与批数据放置 | 必须 | 必须 | 必须，含指定可见设备 |
| tiny 前向、loss、后向、参数更新 | 必须 | 必须 | 必须 |
| 训练、保存、重载、预测、指标 | 必须 | 必须 | 必须 |
| 与 CPU 参考数值比较 | 基准 | float32 容差 | float32 容差 |
| 混合精度 | 扩展验收 | 扩展验收 | 按硬件与实现独立验收 |
| 权重跨设备加载 | 同格式 PyTorch 接收端 | 同格式 PyTorch 接收端 | 同格式 PyTorch 接收端 |
| 独立后端性能基准 | 本机实测 | 本机实测 | GPU 主机实测 |

共同样本、标签、mask 和词表映射要求精确一致；logits、loss、梯度使用按操作、精度和后端制定的绝对/相对容差；随机生成采用任务及统计验证。量化或不同数值路径的质量回归独立评价，不强制生成文本逐字相同。不能为让测试通过而随意扩大容差。

CPU mock 只验证路由与错误处理，不能代替 GPU 数值或性能验收。缺少加速器的日常 CPU 作业可明确跳过硬件测试；被标记为 MPS/CUDA 验收的专用作业缺少硬件时必须失败。MPS 禁止未声明的算子 CPU 回退；CUDA 也要检查预期的模型计算设备。

### 7.2 CI 与测试成本

- PR 默认运行离线 CPU 契约、数学正确性、小模型集成、干净 wheel 安装；不依赖远端模型下载或外部 API。
- MPS 验收在 Apple Silicon runner 运行；CUDA 验收在带 NVIDIA 驱动和兼容 PyTorch 的 Linux GPU runner 运行。
- 专用后端验收在发布及后端相关改动时运行；没有 runner 时该后端保持“待验收”，不能用 CPU 成功替代。
- MLX 用可选安装和独立任务验收；CPU 环境不要求安装 MLX、FlashAttention 或 GPU 专属依赖。
- 较大真实模型、全样本、多 seed、恢复及性能回归按成本分为定期和手动实验；核心恢复语义仍有小模型自动测试。
- PyTorch 与 FAISS 保持独立进程，沿用现有 OpenMP 冲突规避方式。
- 测试报告区分通过、失败、跳过、未执行，绑定源码、依赖、模型及硬件版本。

首版发布条件：公共契约、两种任务的 tiny 配方、干净安装通过；CPU、MPS、CUDA 各有对应真机记录才可同时标记为已验收。安装、依赖和硬件范围按实际验证的平台组合声明，不将 Linux GPU 成功泛化为所有操作系统支持。

### 7.3 首版必须补齐的测试案例

| 优先级 | 测试 | 独立证据与失败判定 |
|---|---|---|
| P0 | 验证／测试不参与 Transformer.fit | spy 记录 fit 收到的样本 ID；只允许 train；改变验证标签不影响拟合状态 |
| P0 | clone 与 trial 隔离 | 更改某 trial 参数／权重／optimizer 后，兄弟 trial 和原组件保持独立 |
| P0 | 标签与归一化 | 用手算小张量核验 shift、mask、权重分母和梯度；不能只调用同一个实现生成期望值 |
| P0 | LoRA + 新增词表 | 基础冻结权重不变；LoRA 与 SID 行更新；保存到新进程后词表／输出合同一致 |
| P0 | checkpoint 恢复 | 固定总 scheduler 预算下，N 步连续运行与 K+恢复至N 的状态、数据顺序和结果对照 |
| P0 | 实验发布 | 在写 checkpoint／预测／指标时注入失败；任何残缺组合都不得进入 completed |
| P0 | 搜索与最终测试隔离 | Search 不取得 test labels；按验证结果选配置，再触发独立最终评估 |
| P0 | 两任务共用框架 | 普通文本与推荐使用相同 Experiment、SFT、Runtime、ArtifactStore，只有 Task/Builder/Decoder 不同 |
| P0 | 干净 wheel 安装 | 在仓库外新环境运行 API/CLI、加载包内 recipe；不依赖 editable 路径 |
| P1 | 真机设备与混合精度 | 模型／batch／梯度确在目标设备；FP16 有参数更新，BF16 检查指定卡 |
| P1 | 不同长度、左 padding 与缓存 | eager/SDPA、单条／batch生成、冷／暖cache在规定容差下符合语义 |
| P1 | 预算与失败试验 | 失败、重试、恢复及 reference/verifier 的消耗纳入预算 |
| P1 | 量化／引擎转换 | 比較规定样本的数值误差和任务质量；不强求随机输出逐字一致 |

`check_component(component, contract=...)` 采用该协议适用的公共用例，并允许组件补充必要 fixture；`check_recipe(recipe, profile="tiny")` 检查类型／能力及真实端到端产物。验收入口必须输出“检查了什么”，不能一个 boolean 覆盖全部设备与算法。

### 7.4 测试目录和 CI 分层

目标测试组织为 `tests/contracts`、`tests/data_pipeline`、`tests/algorithms`、`tests/experiments`、`tests/integration`、`tests/runtimes`、`tests/packaging`；既有测试逐步归档或复用，不为整理目录一次性重写。

| 层级 | 触发 | 资源与网络 | 通过条件 |
|---|---|---|---|
| L0 静态与合同 | 每次 PR | CPU，离线，无模型下载 | schema、clone、数据边界、数学用例通过 |
| L1 小模型集成 | 每次 PR | CPU，本地构造模型／数据 | 两任务训练、保存、重载、预测、恢复通过 |
| L2 打包 | 每次 PR／发布 | 基础包与训练 extra 分别隔离安装 | 仓库外 CLI/API、可选依赖错误信息、包资源通过 |
| L3 后端 | 后端改动／发布 | 真实 MPS/CUDA；可复用缓存 | 显式设备探针与必需用例通过；必需能力不可 skip |
| L4 质量与性能 | 定期／手动 | 缓存真实模型、固定正式数据、多 seed | 样本与预算对齐、回归阈值有基线依据 |

普通 CPU 作业允许跳过 CUDA；声明 CUDA FP32 验收时不能因为无 GPU 全部 skip。BF16、第二张可见 GPU、特定 kernel 可以是单独验收档，报告为“未验收”，不让一个整体绿色 CI 标记掩盖缺口。未来如宣称相应能力已验证，应升级为对应档的必需用例。

## 8. 当前实现与迁移

下表记录 2026-12-25 的实现进展，链接已更新到迁移后的文件。设备策略和 CPU/MPS 小模型链路已在本机执行；CUDA 仅完成实现和模拟策略检查，真机验收待执行：

| 当前事实 | 证据 | 与目标差距 |
|---|---|---|
| 已统一 cpu / mps / cuda:N / auto 解析；auto 按 CUDA → MPS → CPU 执行兼容性探针并记录回退原因 | [device.py](../../src/minillmlab/device.py) | 尚未扩展为通用组件能力注册表；模型专属算子仍由加载与运行阶段检查 |
| CPU/MPS 使用 float32；CUDA 检查原生 BF16，训练使用 FP32 参数与 AMP；显式绑定单设备并隔离每轮 Accelerate 状态 | [runtime.py](../../src/minillmlab/training/runtime.py)、[sft.py](../../src/minillmlab/sft.py) | CUDA 混合精度与多 GPU 可见环境下的指定单卡仍待真机验收 |
| 配置、训练和评估内含推荐专属逻辑 | [config.py](../../src/minillmlab/recommendation/config.py)、[evaluation.py](../../src/minillmlab/recommendation/evaluation.py) | 提取 Task、数据编码、解码、训练和 Runtime 边界 |
| 已有 CPU、MPS CI 与手动 CUDA 验收入口，MPS 包含真实模型 smoke | [CPU/MPS CI](../../.github/workflows/mac-pipeline.yml)、[CUDA CI](../../.github/workflows/cuda-runtime.yml) | CUDA 需要自托管 NVIDIA runner；配置存在不等于硬件验收 |
| CI 构建 wheel，测试主体使用 editable；本地已检查基础 wheel 的干净安装 | [CI](../../.github/workflows/mac-pipeline.yml)、[包定义](../../pyproject.toml) | 将基础包和训练 extra 的干净安装都纳入 CI |
| 已有 SID、mask、梯度、样本核验、初始化及设备切换／小模型重载解码测试 | [应用测试](../../tests/test_mac.py)、[设备测试](../../tests/test_device_runtime.py) | 增加通用契约、搜索隔离、恢复与普通文本任务测试 |

迁移按以下顺序执行：

1. 抽出 Runtime、配置及组件契约，保留旧命令和实验口径；增加三设备解析、能力和测试规格。
2. 通过推荐与普通文本两条 tiny 配方检验共用边界，接入 CPU、MPS、CUDA 真实验收及干净安装。
3. 引入 LoRA、Pipeline、预算搜索与公共验收入口，核验新增 SID 参数训练及数据/状态隔离。
4. 增加可选 MLX、效率配方、偏好学习和交互环境；各组件随实现补测试和支持矩阵。

推荐与文本均调用 minillmlab 的共享 SFT。两个旧包保留模块和命令兼容。中英文 README 保持对应，历史实验结果继续保留原硬件、数据及数值口径。

### 8.1 已有验证与仍缺的证据

以下复用本次讨论中上一轮实施的本地结果；本设计整理没有重新运行这些测试，也没有远程执行 CUDA 工作流。

| 检查 | 已记录结果 | 结论边界 |
|---|---|---|
| 完整应用测试 | 155 passed，8 skipped；另有 58 subtests passed | 5 项跳过需要 CUDA，3 项缺少外部 API key |
| 新增 CLI 自动链路 | 1 passed | 通过 `auto/auto/auto` 完成真实训练和评估；本机选择 MPS |
| SID 独立测试 | 50 passed；59 subtests passed | 与 PyTorch 应用套件分进程 |
| CPU/MPS 小模型 | FP32 eager/SDPA 的训练、更新、保存重载、目录解码通过 | 不是所有模型／算子的后端支持证明 |
| 基础 wheel | 构建、全新 venv 安装、仓库外 CLI 和包资源检查通过 | 未在该干净环境安装训练 extra；不等于三后端的干净训练安装验收 |
| CUDA | 编号、能力、路由及精度策略的模拟测试通过 | FP32/FP16/BF16 和第二张 GPU 的真实执行待验收 |

本轮 RunContext 管理设备、运行目录、线程、模型 seed 和数据 seed。事件、取消信号与通用预算计数器尚待扩展。SFT 检查点支持推理，暂未保存 optimizer、RNG 和迭代器状态。

### 8.2 按可验收里程碑推进

版本顺序见 [v0.1.0 至 v1.0.0 迭代路线](../../README.zh-CN.md#迭代路线)。v0.1.0 和 v0.2.0 落地了 M1、M2 的核心流程。后续计划将 M3 拆为 LoRA（v0.3.0）、断点续训（v0.4.0）和预算搜索（v0.5.0）。v0.6.0 至 v0.9.0 用 M4、M5 的代表性实验检验框架能否复用。v1.0.0 以公共接口、配置和产物格式稳定、核心配方可复现为验收目标。M0 的硬件验证贯穿各版本。

| 阶段 | 实施范围 | 可交付物 | 进入下一阶段的条件 |
|---|---|---|---|
| M0 运行基础 | 延续 CPU/MPS/CUDA 策略，补真实 CUDA 证据 | Runtime、设备检查、后端支持清单 | CPU/MPS 已有证据；CUDA 并行推进，未完成则维持待验收标签 |
| M1 契约与数据 | Component、TaskSpec、DatasetView、Registry、RunContext、schema | 参数与状态规范、验证集路由、静态组合检查 | clone／泄漏／非法组合测试通过 |
| M2 双任务管线 | 拆开现有推荐专属数据、模型加载、训练、解码、评估 | 推荐＋普通文本两个 tiny recipe，统一 Experiment | 两任务完整端到端；旧推荐基线身份和口径保持一致 |
| M3 组合与实验 | LoRA、新 SID 参数策略、checkpoint、BudgetedSearch、ArtifactStore | 全参数／LoRA 对照、独立搜索、恢复和原子发布 | P0 测试通过；clean wheel与已声明后端验收通过 |
| M4 扩展验证 | RAG、DPO、生成 profiler、基础缓存 | 新 Track 使用已有契约，必要时提出兼容扩展 | 无需复制实验系统；各算法有独立正确性和tiny实验 |
| M5 进阶方向 | GRPO/Agent、推测解码、量化、推理时计算、可选 MLX | 按组件逐项发布的实现与硬件证据 | 组合测试、跨引擎边界和质量／成本对照通过 |

**M1–M3 是首个模块化框架版本的主线。** 不把所有 Track 全部填满作为首版完成条件。发布可以先声明 CPU/MPS 档，CUDA 档等待真机；不能把该顺序解释为放弃 CUDA 目标。

### 8.3 v0.2.0 的迁移边界

| 能力 | 当前实现 | 验收方式 |
|---|---|---|
| 旧包兼容 | minionerec 只保留别名和命令入口，内置 YAML 随推荐任务包安装 | 禁用两个旧包仍可构造配方和解析命令，旧导入指向同一模块 |
| 组件组合 | ComponentRegistry 按本地注册名构造任务、估计器与解码器 | 拒绝重复名称、未知名称和未经注册的导入路径 |
| 单次执行 | RunContext 统一设备、精度、种子和训练隔离，ArtifactStore 管理暂存、失败与校验 | 设备路由、失败留痕和文件篡改测试 |
| 模型与评估 | Experiment 调用 Estimator 的保存重载接口，EvaluationProtocol 处理指标 | 数值估计器独立测试、文本与推荐重载一致性检查 |
| 推荐实验 | 推荐任务包维护冻结样本、SID 初始化、约束解码与基线 | 逐样本来源、监督指纹、预测顺序及完整候选校验 |
| 多 seed 消融 | ExperimentGroup 调度分阶段子进程并检查计划，评估结果引用训练清单指纹 | 固定任务记录、预算、同 seed 初始权重和评估协议，兼容旧结果汇总 |

实现与测试见[项目结构](../project-structure.md)、[框架契约测试](../../tests/test_architecture.py)和[标题消融测试](../../tests/test_alignment_ablation.py)。

发布前完成三类回归：历史产物可重新核验；同一固定输入的数据编码／监督位置保持一致；同后端、同依赖的小模型结果满足预先规定的一致性标准。训练数值如果因明确修复而变化，发布新协议和对照证据，不伪装为纯目录重构。

## 9. 目标 API、配置与使用流程

本节全部是未来接口示例。**当前可执行入口仍是 `doctor/prepare/train/evaluate/compare/history-ablation/sid`；目前没有 `experiment/search/track/check` 等新命令。**

### 9.1 Python API

```python
# 目标 API 示例，不是当前可运行代码。
recipe = Recipe(
    task=NextItemTask(metric_unit="complete_sid"),
    dataset_builder=RecommendationDatasetBuilder(tasks=["history_to_sid"]),
    pipeline=Pipeline([
        ("encoding", TaskEncoder(template="shared", cutoff_len=256)),
        ("estimator", CausalLMEstimator(
            model=HFModelSpec("Qwen/Qwen2.5-0.5B", local_files_only=True),
            adapter=LoRAAdapter(rank=8, sid_embeddings="train_new_rows"),
            runner=SFTRunner(),
            objective=SupervisedTokenObjective(normalization="microbatch_mean"),
        )),
    ]),
    decoder=CatalogBeamDecoder(top_k=10, num_beams=10),
    evaluator=RecommendationEvaluator(),
)

experiment = Experiment(
    recipe=recipe,
    runtime=RuntimeConfig(engine="torch", device="auto", precision="float32"),
    budget=Budget(max_optimizer_updates=20),
)
result = experiment.run(dataset=dataset_bundle)

search = BudgetedSearch(
    experiment=experiment,
    param_grid={"pipeline__estimator__adapter__rank": [4, 8, 16]},
    selection=Selection(metric="HR@10", direction="maximize", split="validation"),
    budget=SearchBudget(max_trials=3),
)
search.fit(training_data, validation_data=validation_data)
```

`dataset_bundle` 包含独立的 split 角色；Experiment 按所需角色路由，Search.fit 只接受 train/validation。示例中的检索器、LoRA 和 Runtime 是配置组件；真正的权重实例在校验和设备选择后创建。

`Experiment.run` 默认执行训练和验证；最终 test 评估是显式阶段。Search 调用同一执行器时只提供 train/validation 的访问能力，不因为完整数据清单存在于磁盘就自动打开测试标签。

### 9.2 YAML schema 与覆盖规则

目标 schema 示例：

```yaml
schema_version: 2
name: rec_lora_local
track: generative_rec_agent
profile: local
workspace: .
output_dir: outputs/experiments/rec_lora_local

task:
  type: next_item
  metric_unit: complete_sid
data:
  source: frozen_recommendation_bundle
  bundle: data/baselines/Industrial_and_Scientific_1000_seed42
  builder:
    type: recommendation
    tasks: [history_to_sid]
  encoding:
    template: shared
    cutoff_len: 256
model:
  provider: transformers
  name_or_path: Qwen/Qwen2.5-0.5B
  local_files_only: true
adaptation:
  type: lora
  rank: 8
  vocabulary:
    layout: all_new
    initialization: normal
    standard_deviation: 0.02
    trainable_scope: new_rows
training:
  runner: sft
  objective: supervised_token
  normalization: microbatch_mean
  optimizer: {type: adamw, learning_rate: 0.0002}
  micro_batch_size: 1
  gradient_accumulation_steps: 8
  checkpoint_selection: last_update
budget:
  max_optimizer_updates: 20
runtime:
  engine: torch
  device: auto
  precision: float32
  attention: eager
  quantization: none
  strategy: single_device
generation:
  decoder: catalog_beam
  top_k: 10
  num_beams: 10
evaluation:
  protocol: recommendation_sid_v1
  metrics: [HR@1, HR@10, NDCG@10]
seeds:
  model: 42
  data: 42
  generation: 42
```

以上配方用于说明组合，不预先声称 LoRA 或学习率在该数据上有效。Bundle 内固定的数据角色和清单优先保持原身份；`profile` 仅提供默认值，不能重采样一个已经冻结的 bundle。

覆盖顺序为包内默认 → profile → recipe → 显式 CLI override。展开后保存 `requested.yaml` 和 `resolved.yaml`；记录每个重要默认值及实际设备，避免只保存用户输入而丢失最终配置。路径相对声明的 workspace 解析，模型和数据的真实身份在 manifest 固定。

新配置的 `precision` 区分 `float32/mixed_float16/mixed_bfloat16/auto`；训练参数 dtype 与计算 dtype 分开。推理默认从解析后的精度策略得到权重 dtype，也允许独立显式配置，二者都进入协议。

旧平铺配置通过 LegacyConfigAdapter 转换：原 `device/dtype/attention` 保持语义；例如当前 CUDA `dtype=float16` 对应训练 FP32 参数＋FP16 AMP、推理 FP16 权重。未带版本的旧配置仍按旧 schema 校验；配置版本、组件版本和 artifact 版本独立管理，不强行共用一个数字。

### 9.3 CLI 与学习流程

| 目标命令 | 职责 |
|---|---|
| `track list/show` | 查看方向、组件成熟度、学习前置条件与配方 |
| `explain <component>` | 打开对应机制说明、小例子和自检题 |
| `inspect --recipe ...` | 查看展开配置、数据样例、mask、参数分组；重型加载显式触发 |
| `check --recipe ... --profile tiny` | 执行公共合同和必要的小规模真实验收 |
| `experiment run --recipe ...` | 开始一次有预算、有产物的实验 |
| `experiment resume <run_id>` | 校验并恢复到兼容 checkpoint |
| `search --recipe ... --space ...` | 仅用验证集进行有预算搜索 |
| `compare <run_ids>` | 检查比较轴与不变量，输出分组结果和差异 |

完整学习过程：选 Track → 阅读机制 → inspect 数据与参数 → 运行 tiny → 固定 local 基线 → 一次替换一个组件 → 搜索或消融 → 核验结果和成本 → 保存学习记录。已有 `train/evaluate` 命令继续工作，未来可以作为已注册推荐 Recipe 的快捷入口。

## 10. 扩展、依赖、发布与本地资源

### 10.1 新增组件的最短路径

1. 确定它属于 Transformer、Adapter、Objective、Decoder、Retriever、Policy 或其它已有协议。
2. 添加参数 schema、输入输出类型与 CapabilitySpec，注册稳定名称及版本。
3. 给出一个独立正确性用例和一个 tiny recipe，复用公共 `check_component`。
4. 在目标后端执行并登记证据；其它后端标注未验证或不支持。
5. 增加机制说明、inspect 示例、使用边界和一项受控对照。

首版只使用包内显式注册表；后续可使用 Python entry point 注册用户已安装的插件，不从配方自动执行下载来的代码。不为每个新方法修改 CLI 的分支表。

### 10.2 依赖与安装分层

| 层 | 依赖策略 |
|---|---|
| 基础包 | 配置、类型、注册、报告读取；不因为 `--help` 导入 torch |
| PyTorch 训练 | 固定经过验收的 torch/transformers/accelerate 组合；HF 兼容适配集中在 Runtime/Runner |
| 检索／SID | FAISS、约束聚类等按需安装；PyTorch/FAISS 按已知环境约束分进程 |
| LoRA／偏好学习 | 按组件引入并锁定已验收库；第三方 Trainer 也必须满足公共数据和产物合同 |
| MLX | 独立可选依赖和支持范围，不成为 CPU/Linux 安装必需项 |
| CUDA 特有实现 | FlashAttention、量化 kernel 按组件显式声明，不把它们视为普通 CUDA 训练前提 |
| 外部模型 API | 单独 provider、认证与测试标记；离线核心测试不依赖 API key |

当前 extras 保持兼容；未来依赖组名称随组件发布增加。基础包 `doctor` 可提供静态依赖报告，设备探针则要求对应运行依赖；缺失时给出准确的安装项，不能静默跳过必需检查。

### 10.3 资源、可观察性和版本策略

单设备默认串行实验，模型和 tokenizer 下载到工作区外缓存；输出目录保留可追溯产物并通过保留策略管理大 checkpoint。模型文件可以只读共享，加载实例和优化器不可跨 trial 共用。

日志采用结构化事件＋适量进度输出，报告一次运行状态检查不要求持续轮询。用户可以单次查询当前阶段、实际预算、最近提交的 checkpoint 和最近错误；状态不依赖解析面向人的进度文本。

首次使用需要显式准备模型／数据；tiny 默认离线，local 遵守 `local_files_only`。模型和数据许可、revision、来源记录在清单中；日志和发布报告不保存认证凭据，外部工具默认使用本地可重放环境。

公共 API、配置 schema、产物 schema 分别版本化。组件行为或指标口径变化使用明确版本／迁移适配，旧 checkpoint 与报告保留原解释。中英文 README 的可执行命令和支持声明同步；详细学习材料先以中文保证完整性。

## 11. 决策记录与实施检查单

### 11.1 关键取舍

| 决策 | 理由 | 代价与控制 |
|---|---|---|
| 统一组件接口与 clone 语义 | LLM 有生成、词表、轨迹和设备状态 | 明确定义数据角色与 metadata routing，提供合同测试 |
| Track 只组织路线和配方 | 同一 LoRA、检索器、decoder 会被多个方向使用 | 用共享注册表约束算法实现的唯一来源 |
| 统一用户入口，保留不同算法执行器 | DPO、GRPO、Agent 的数据与采样循环不同 | 共享事件、预算、模型身份和产物，不抽象掉算法差别 |
| PyTorch 为首个共同引擎，MLX 独立适配 | CPU/MPS/CUDA 已有可运行基础 | 接受少量后端实现差异，以相同语义和分层验收约束 |
| FP32 为跨设备参考，低精度单列 | 容易建立可解释的数值基准 | 内存与速度可能较差，低精度必须用独立证据换取性能 |
| 样本构造与 Transformer 分离 | 训练扩增和预测变换语义不同 | 多一个明确对象，换取验证集路由和样本身份可靠 |
| 有界、串行搜索优先 | 个人设备的内存和显存有限 | 暂不提供多卡并发调度，预算与状态先完整 |
| 增量提取现有推荐链路 | 已有实验身份与回归依据有价值 | 用适配器过渡，并以里程碑消除临时耦合 |

### 11.2 下一轮实现检查单

- [x] 建立参数／clone 合同与本地组件注册表。
- [ ] 增加 ComponentSpec 和组件能力匹配。
- [ ] 建立 DatasetView、TaskSpec、GenerationResult 及数据角色权限。
- [x] 明确 Pipeline 的 train/validation/predict 路由和 DatasetBuilder 映射。
- [x] 将现有 Runtime 接入 RunContext，保留旧 CLI 和运行元数据。
- [x] 让 Experiment 通过 Estimator 和 EvaluationProtocol 运行不同任务。
- [x] 把推荐目录、SID 初始化、解码与排名评估移入推荐任务包。
- [x] 将模型加载后端与 SFT 训练策略分离。
- [x] 增加普通文本 tiny recipe，与推荐配方共用执行和产物管理。
- [x] 在 CPU 验收 LoRA 与新增词表的参数分组、更新、保存和推理重载。
- [x] 在文本与推荐任务中验证固定深度循环模型和生成缓存策略。
- [x] 增加推理检查点、重载一致性、失败留痕和原子发布测试。
- [x] 让标题消融通过 ExperimentGroup 运行，检查配对条件和产物来源。
- [ ] 增加训练检查点状态、attempt 和精确恢复测试。
- [ ] 增加 BudgetedSearch 的预算、trial 隔离与验证集选择。
- [x] 将干净 wheel 的基础安装和训练安装纳入 CPU CI。
- [ ] 在 NVIDIA 真机上执行 CUDA 验收，分别登记 FP32、FP16、BF16 和指定卡证据。
- [ ] 在上述基础通过后，按第 5 节逐项加入第二批 Track 配方。

上述任务按阶段实现。当前已落地组件配置克隆、数据角色与来源隔离、线性 Pipeline、共享 SFT、
双任务 tiny 配方、真实推荐配方、推理 checkpoint、原子实验发布和批量消融调度。开发版新增模型加载、LoRA 和统一生成入口，详见[模型适配实验](../experiments/adaptation-20261226/report.md)。通用能力注册、完整 Pipeline 状态持久化、恢复训练和 BudgetedSearch 仍待实现。
