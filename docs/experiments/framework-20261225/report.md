# MiniLLMLab 基础框架验收

日期：2026-12-25。范围：品牌与安装入口迁移、组件与数据契约、两个任务共享 SFT、
实验产物发布。属于设计中 M1/M2 的首批实现，不代表 M3 或所有 Track 已完成。

## 本轮实现

- 发行包、公共 Python API、主 CLI 使用 `minillmlab`，兼容原 `minimaconerec`/`minionerec` 推荐入口。
- 组件配置与训练状态分离；clone 不复制权重；Pipeline 支持具名参数与验证集路由。
- 数据带有 schema、role、sample_id、source_id；按来源记录拒绝跨集合重叠。
- TextTask/RecommendationTask 共用 SFT estimator；新旧推荐链路共用训练引擎及加权损失。
- 实验记录样本与源码指纹、实际曝光、预测和指标；保存重载验证后原子发布，失败留下记录。
- 中英文 README、致谢保留 MiniOneRec 来源、贡献归属与原始引用；上游 README 和 LICENSE 未改动。

## 实测结果

环境为 Apple Silicon macOS、Python 3.12.14、PyTorch 2.8.0。

| 验收项 | 结果 | 边界 |
|---|---|---|
| 完整应用测试 `pytest tests -q -rs` | 168 passed、10 skipped，另有 58 subtests passed；138.01 秒 | 跳过 7 个 CUDA 用例与 3 个需外部 API 密钥的用例 |
| SID 独立测试 `pytest sid_generation/tests -q` | 50 passed，另有 59 subtests passed；3.95 秒 | 与 PyTorch 应用测试分进程 |
| 新框架普通文本任务 | CPU、MPS 均完成训练、权重更新、保存、重载、预测及实验哈希核验 | 随机 tiny 模型，每次测试 1 次更新、2 条样本曝光 |
| 新框架 SID 推荐任务 | CPU、MPS 均完成以上流程，另验证新增 SID embedding 更新与目录内合法解码 | 相同测试预算；Top1 完整 SID，不是正式推荐质量实验 |
| 失败保护 | 注入训练失败后保留 `.incomplete`，不发布成功目录；修改指标文件后核验失败 | 不支持从失败记录恢复 optimizer 状态 |
| 干净 wheel 基础安装 | 仓库外独立 venv 中三个命令入口、配方索引和内置配置可用 | 仅导入框架和解析命令不加载 torch |
| 干净 wheel 双任务训练 | 安装 `[train]` 后，在 `/tmp` 从 site-packages 运行文本与推荐配方；均完成 CPU 训练、重载、预测与 verify | 每个配方 1 次更新、2 条样本曝光；推荐另执行显式最终测试 |
| 文档 | 中英文命令块一致，新增文档本地链接有效，来源与致谢链接存在 | 历史实验数值保持原口径 |

安装包：`minillmlab-0.1.0-py3-none-any.whl`。
SHA-256：`181e8c07d010cf20a1b3aa35648f55fbe9de3898941d6527dae21daf9fcd3838`。

完整本地日志位于 `/tmp/minillmlab-all-tests.log`、`/tmp/minillmlab-sid-tests.log`、
`/tmp/minillmlab-build.log`、`/tmp/minillmlab-wheel-check.log`、
`/tmp/minillmlab-wheel-text.log`、`/tmp/minillmlab-wheel-rec.log`；这些日志未随仓库发布。
可通过[框架指南](../../framework-quickstart.md)和[测试源码](../../../tests/test_minillmlab.py)重新验收。

干净 wheel 的完整运行产物位于 `/tmp/minillmlab-wheel-text` 和 `/tmp/minillmlab-wheel-rec`。
文本验证损失为 5.52422285，推荐验证损失为 5.60626364，均为有限值；
两者分别记录 8 和 6 个实际监督位置。推荐验证/测试各 2 条样本，
完整 SID 命中均为 1/2；这是合成数据流程验收，不解释为泛化效果。
安装训练依赖时官方 PyPI 下载超时，切换清华镜像后安装成功；配方执行无需联网。

## 未完成范围

NVIDIA CUDA 尚无真机结果，新增 CUDA 用例及专用工作流不等于硬件验收通过。
LoRA、BudgetedSearch、完整恢复训练、通用能力注册表、任意 Transformer 状态持久化、
RAG/DPO/GRPO 和 MLX 继续属于后续计划。

当前 checkpoint 仅含推理模型与 tokenizer；不包含 optimizer、scheduler、数据游标和
完整随机状态。实验的完全匹配率使用合成数据，不能作为正式模型效果结论。
