# MiniMacOneRec

基于 MiniOneRec 的个人 Mac 实验项目，在 Apple Silicon 上完成生成式推荐的数据准备、监督微调、商品目录约束解码和同样本指标复核。

本仓库的个人改动由楚然维护。原始模型、算法和论文来自 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 及其贡献者；原项目介绍与引用保存在 [README.upstream.md](README.upstream.md)，许可证保存在 [LICENSE](LICENSE)。

## 我的修改

| 范围 | 本项目新增或修改的内容 |
|---|---|
| Mac 运行链路 | 可安装 Python 包、统一 CLI、CPU/MPS 设备选择、真实 Qwen2.5-0.5B 训练和解码 |
| 数据与监督 | 固定训练样本、数据指纹、共享提示词、监督位置检查、明确的 SID 编号和独立正态初始化 |
| 评估与实验 | 同样本热门基线、多 seed 指标复核、逐样本预测、带权训练、固定模型的历史消融 |
| 工程验收 | Mac 依赖、应用和 SID 分进程测试、wheel 构建、GitHub CPU 与自托管 Mac/MPS 检查 |
| 项目整理 | MiniMacOneRec 名称、新命令入口、个人改动说明和重新建立的提交历史 |

详细范围及上游基准见 [个人修改说明](docs/my-changes.md)。重新建立历史后，提交记录从当前项目快照开始；提交作者表示快照与修改的维护者，继承代码的原创归属仍属于原作者。

## 快速运行

在项目根目录执行，已验证 Python 3.12.14：

```bash
python3.12 -m venv "$HOME/.cache/minionerec/mac-venv"
source "$HOME/.cache/minionerec/mac-venv/bin/activate"
python -m pip install -r requirements-mac.txt

minimaconerec doctor --device mps
minimaconerec prepare --config mac_smoke
minimaconerec train --config mac_smoke
minimaconerec evaluate --config mac_smoke
minimaconerec compare --config mac_smoke \
  --output-dir outputs/mac/smoke-comparison outputs/mac/smoke
```

默认配置只读取本机缓存的 `Qwen/Qwen2.5-0.5B`。首次准备模型、指定本地权重、完整测试和新实验输出目录见 [Mac 运行指南](docs/mac-running.md)。两步训练用于验收链路；效果比较使用固定完整测试集和多 seed。

发行包和推荐命令名为 `minimaconerec`，也可用 `python -m minimaconerec`。原 `minionerec` 命令、Python 模块和 `python mac.py` 保持兼容；已有虚拟环境与模型缓存路径继续使用。

## 文档与验证

- [Mac 运行指南](docs/mac-running.md)：安装、训练、评估、SID 算法及 CI。
- [项目结构](docs/project-structure.md)：模块边界、实验合同和验收口径。
- [Mac 学习笔记](docs/minionerec-mac-learning.md)：问题、配对实验及结论边界。
- [实验索引](docs/experiments/README.md)：保留的报告、聚合指标与来源。

```bash
python -m pip install -e ".[train,dev,faiss]"
python -m pytest tests
python -m pytest sid_generation/tests
python -m build --wheel --outdir "$HOME/.cache/minimaconerec/wheels"
```

两组测试必须使用独立进程，避免本机 PyTorch 与 FAISS 的 OpenMP 冲突。Mac/MPS CI 需要在线的自托管 Apple Silicon runner；配置检查与真实硬件验收的区别见运行指南。
