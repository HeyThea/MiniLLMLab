# Acknowledgements / 致谢

MiniLLMLab grew out of a personal learning and experimentation project based on
[MiniOneRec](https://github.com/AkaliKong/MiniOneRec). The original MiniOneRec
authors and contributors retain credit for their inherited code, generative
recommendation pipeline, SID-related methods, research, and papers.

MiniLLMLab 源于对 MiniOneRec 的学习、复现与扩展。感谢 MiniOneRec 原作者及贡献者提供的
生成式推荐代码、SID 相关方法和研究工作。项目更名不改变继承实现的来源与原创归属，
也不表示本项目由上游作者维护或背书。

本项目的个人修改由楚然（Churan）维护，包括本地设备适配、正确性检查、对照实验、
学习文档，以及后续 MiniLLMLab 的组件契约、共享训练引擎、任务适配和实验管理。
早期本地实验使用 MiniMacOneRec 名称；历史报告保留当时的模型、数据与实验口径。

- [Original introduction and paper citations / 上游介绍及论文引用](README.upstream.md)
- [License / 许可证](LICENSE)
- [Personal modification notes / 个人修改说明](docs/my-changes.md)
- [Retained experiments / 实验记录](docs/experiments/README.md)

MiniLLMLab also uses PyTorch, Hugging Face Transformers, Datasets, Accelerate,
Tokenizers, and the other dependencies declared in `pyproject.toml`. Their code,
models, and datasets remain subject to their respective licenses. The offline tiny
recipes instantiate the Qwen2 architecture in Transformers with random weights;
they do not bundle pretrained Qwen weights.
