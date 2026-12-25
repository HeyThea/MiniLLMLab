# MiniLLMLab

**English** | [简体中文](README.zh-CN.md)

**A modular lab for learning and running small LLM experiments locally on CPU, Apple MPS, and NVIDIA CUDA.** MiniLLMLab builds on the generative recommendation experiments developed from MiniOneRec, and adds reusable components, task adapters, and reproducible experiment records.

The framework provides consistent interfaces for parameter management, component cloning, training, and prediction. A `Pipeline` combines task transforms and an estimator; an `Experiment` records execution and publishes verified outputs. Text and recommendation tasks share the same SFT training engine and runtime. This is an early implementation of the [framework design](docs/design/framework-design.md), not yet the full roadmap.

The current SFT and evaluation CLI supports automatic device selection, explicit `cuda:N`, and device/precision/attention preflight checks. CPU and MPS have passed tiny training, save/reload, and decoding tests; CUDA implementation and hardware tests are present, but NVIDIA hardware acceptance is still pending.

The personal modifications in this repository are maintained by 楚然 (Churan). MiniLLMLab originates from [MiniOneRec](https://github.com/AkaliKong/MiniOneRec); inherited code and research contributions remain credited to the original authors. See [Acknowledgements](ACKNOWLEDGEMENTS.md), the preserved [upstream introduction and citations](README.upstream.md), and [LICENSE](LICENSE). Earlier local experiments used the name MiniMacOneRec.

## What works today

| Area | Implemented | Still planned |
|---|---|---|
| Components and data | Configuration-only cloning, named pipeline parameters, schema/role checks, source-level split checks, training-only transformer fitting | General capability registry, richer dataset builders |
| Tasks and training | Shared full-parameter SFT for text and SID recommendation; two offline tiny recipes | LoRA, resumable training, DPO/GRPO |
| Experiments | Requested/runtime configuration, fingerprints, observed budgets, validation predictions, explicit final-test evaluation, checkpoint reload verification, atomic publication | BudgetedSearch and generic pipeline-state persistence |
| Devices | PyTorch CPU/MPS/CUDA selection and preflight; CPU/MPS tiny acceptance | NVIDIA hardware acceptance; MLX engine |

## Learning tracks and recipes

| Learning track | Runnable recipe | Planned methods |
|---|---|---|
| Foundations & Adaptation | `text_sft_tiny`: supervised text fine-tuning | LoRA, resumable training |
| Generative Rec-Agent | `rec_sft_tiny`: SID recommendation and catalog-constrained decoding | Recommendation environment, agent tools |
| Generative Efficiency | None yet | Quantization, prefix caching, speculative decoding |
| Decision & RL | None yet | DPO, GRPO, PPO |
| Retrieval & Memory | None yet | BM25, hybrid retrieval, RAG |
| Reasoning & Test-time Compute | None yet | Best-of-N, self-consistency, verifiers |

Run `minillmlab recipes` in a terminal to view the recipe index. See the [framework guide](docs/framework-quickstart.md) for usage and the Python API.

## Offline quick start

With Python 3.10+ (tested on 3.12), run from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train]"

minillmlab doctor --device auto
minillmlab recipes
minillmlab run --recipe text_sft_tiny --device auto --output-dir outputs/lab/text
minillmlab run --recipe rec_sft_tiny --device auto --output-dir outputs/lab/rec
minillmlab verify outputs/lab/rec
```

After installing dependencies, these recipes need no network access or pretrained weights: they create a tiny random one-layer Qwen2 and byte tokenizer locally. Two optimizer updates test the mechanism and artifact lifecycle, **not model quality**. Default runs use training and validation only; add `--evaluate-test` for an explicit final test pass. Use a fresh output directory for each run. Artifacts include `experiment.json`, `training.json`, `metrics.json`, predictions, and an inference `checkpoint/`; failures stay in a sibling `.incomplete` directory.

The distribution and recommended command are now `minillmlab`; `python -m minillmlab` also works. Existing `minimaconerec`, `minionerec`, and `python mac.py` recommendation commands remain available, as do existing caches and configurations. When migrating an environment that installed an earlier distribution, uninstall `minimaconerec`/`minionerec` **before** reinstalling MiniLLMLab so their uninstallers cannot remove shared command aliases.

## Learn from the recommendation experiments

Main pipeline: chronological interaction data → item semantic IDs (SIDs) → supervised fine-tuning → catalog-constrained decoding → recommendation metrics.

Start with the [learning overview](docs/learning/README.md) for supervision, SID initialization, recommendation evaluation, and auxiliary title tasks. The [experiment index](docs/experiments/README.md) contains detailed results and controlled comparisons; the [running guide](docs/mac-running.md) covers model setup, configurations, and commands for the existing Qwen recommendation pipeline. These materials are currently in Chinese.

## Development and validation

See the [project structure](docs/project-structure.md) for source responsibilities. Install development dependencies, then run the application and SID suites separately:

```bash
python -m pip install -e ".[train,dev,faiss,sid]"
python -m pytest tests
python -m pytest sid_generation/tests
```

The suites run in separate processes to avoid OpenMP conflicts between PyTorch and FAISS. See the [framework acceptance report](docs/experiments/framework-20261225/report.md) for the current validation scope.

## Contributions and acknowledgements

This project's extensions cover the modular framework, device support, experiment validation, and learning materials; see the [personal modification notes](docs/my-changes.md). MiniOneRec's provenance, original contributions, and citations are preserved in the [acknowledgements](ACKNOWLEDGEMENTS.md) and [upstream README](README.upstream.md).
