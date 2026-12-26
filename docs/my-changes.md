# MiniMacOneRec 个人修改说明

维护者：楚然。整理日期：2026-12-22。

## 来源与范围

本项目以 [MiniOneRec](https://github.com/AkaliKong/MiniOneRec) 的提交 `0cbd94de9ea58c59a6b05d4d1dbda7edf8d5b3b1` 为基准。原生成式推荐框架、SID 算法、数据处理脚本、论文与其他继承实现仍归原作者及贡献者所有，见 [原项目 README](../README.upstream.md) 和 [Apache-2.0 许可证](../LICENSE)。

重建前的三条个人提交为 `1159d75`（Mac 链路）、`5ed5572`（fire 依赖）、`db03e92`（Mac/MPS CI），相对基准共修改 73 个文件。新增行数主要包含固定数据和实验产物，不能视为原创代码量。

## 个人改动清单

| 分组 | 文件或目录 | 修改目的 |
|---|---|---|
| 可安装应用 | `pyproject.toml`、`requirements-mac.txt`、`src/minillmlab/`、`mac.py` | 为数据准备、训练、评估和实验提供统一入口与依赖 |
| Mac 设备适配 | `src/minillmlab/device.py`、`src/minillmlab/training/` | 明确设备选择、CPU/MPS 配置、运行清单和实际训练计数 |
| 数据与 SID | `src/minillmlab/recommendation/prepare.py`、`src/minillmlab/recommendation/modeling.py`、`configs/mac_*.yaml`、`data/baselines/` | 固定样本与指纹，检查 SID 编号、初始化和监督位置 |
| 评估与扩展 | `src/minillmlab/recommendation/evaluation.py` | 商品目录约束解码、同样本对比、指标重算、热门基线与历史消融 |
| 原入口调整 | `sft.py`、`evaluate.py` | 去除无用 CUDA 依赖导入；训练入口支持明确的 SID 初始化方案 |
| 验收与 CI | `tests/test_mac.py`、`tests/test_sft_initialization.py`、`.github/` | 入口、监督、解码、数据篡改拒绝、CPU/MPS 前向对比与真实 MPS 产物校验 |
| 文档与本地运行 | `docs/`、`.trae/environments/`、`.gitignore`、`.gitattributes` | 保留实验依据和运行方式，隔离本地缓存、模型、日志和构建产物 |

SID 生成器等既有实现通过新入口调用，其原始实现不属于本轮新增算法。

## 本轮改名

项目名称为 `MiniMacOneRec`，Python 发行包与推荐 CLI 为 `minimaconerec`。新增 `python -m minimaconerec` 入口；保留 `minionerec` 内部模块和旧命令兼容已有脚本、checkpoint 与实验记录。历史实验中的名称、路径和源码指纹保持原样，继续反映实验发生时的状态。

主 README 改为本项目介绍，原 README 独立保留。已有缓存和虚拟环境没有迁移；仓库目录名称不影响使用已安装命令。

## 提交历史

按照维护者选择，项目从包含继承代码和个人修改的快照重新建立 Git 历史，不再继承上游提交作为祖先。新的根提交由维护者署名；这不改变继承代码的来源和许可证，也不表示维护者独立创作了整个仓库。

重建前的完整历史已在项目外备份为 Git bundle。需要恢复或精确复核原始 diff 时，可从该备份取回原提交。
