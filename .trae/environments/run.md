# MiniMacOneRec 本地运行

运行按钮读取 [run.json](run.json) 中的 `mac-validation` 动作，工作目录为项目根目录。该动作调用已维护的公开 CLI，执行有限的 MPS 验收流程，每次使用新的输出目录。

## 通用前置条件

当前已验证 macOS arm64、Python 3.12.14、PyTorch 2.8.0 与 Transformers 4.57.1。依赖安装和模型路径配置见 [Mac 运行指南](../../docs/mac-running.md)。

默认解释器位于用户缓存目录的 `minionerec/mac-venv/bin/python`；也可通过 `MINIMACONEREC_PYTHON` 指定已安装项目依赖的 Python，旧变量 `MINIONEREC_PYTHON` 仍兼容。发行包为 `minimaconerec`，动作使用同名模块入口。MPS 必须可用，Qwen2.5-0.5B 权重和 tokenizer 必须已缓存；默认配置仅从本地加载。

## Action: mac-validation

完整命令以 JSON 为准。它顺序执行环境检查、数据准备、两步训练、目录约束评估和同样本对比；任何步骤失败都会停止后续步骤。输出位于忽略的 `outputs/mac/local-validation-<时间戳>/`。

首次安装依赖属于单独的环境准备，不在运行按钮中自动安装。正式 375 步训练、带权训练、历史消融与 SID 算法见运行指南，不在最小验收中默认执行。

### 已验证结果与边界

公开 CLI 已在 MPS 上完成真实 Qwen2.5-0.5B 加载、训练、checkpoint 保存、4 条样本解码和指标复核。每条生成 10 个合法且唯一的完整 SID；两步训练只验收执行链路，不用于效果结论。

本机 PyTorch 和 FAISS 同进程加载会发生 OpenMP 冲突；应用与 SID 测试必须分进程执行。SID CLI 本身使用子进程，不需要放宽重复库检查。

该项目为 CLI，无需浏览器或应用窗口；命令正常结束后可查看对应输出目录中的报告和清单。
