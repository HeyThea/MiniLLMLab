# MiniLLMLab

**English** | [简体中文](README.zh-CN.md) · [Design](docs/design/framework-design.md) · [Quick start](docs/framework-quickstart.md) · [Experiments](docs/experiments/README.md)

**MiniLLMLab is a modular framework for learning how LLMs work through reproducible local experiments.** Hold the data and budget fixed, swap one component, and measure how quality and compute costs change.

**v0.2.0** brings text fine-tuning and Amazon product recommendation into one training and evaluation workflow. **v0.3.0 is in development.** The same recipe can now switch between full fine-tuning and LoRA, or test weight sharing with a tiny looped model.

## How it works

A learning track groups related recipes. Each recipe specifies the data, task, model, and budget. Run it from the CLI or Python API.

```text
Recipe → Experiment
         ├── Pipeline             Transform inputs, train, and predict
         │   └── SFT              Combine a model, adaptation policy, and generation settings
         ├── RunContext           Manage device, precision, and seeds
         ├── EvaluationProtocol   Check sample order and compute metrics
         └── ArtifactStore        Save and verify checkpoints, predictions, and metrics
```

**Do product titles improve next-item prediction?** Use `ExperimentGroup` to run the three [title alignment experiments](docs/experiments/alignment-20261224/report.md) with matching seeds. Compare them at a fixed number of optimizer updates, then at a fixed number of recommendation examples seen.

## Roadmap

Versions from v0.4.0 onward are planned. The [design milestones](docs/design/framework-design.md#82-按可验收里程碑推进) prioritize training and experiment management, then new learning tracks and a stable public API.

| Version | Focus | What to verify |
|---|---|---|
| [v0.1.0 · Complete](docs/experiments/framework-20261225/report.md) | Shared supervised fine-tuning (SFT) | Reproduce text and recommendation predictions after checkpoint reload |
| [**v0.2.0 · Current**](docs/experiments/rec-migration-20261226/report.md) | Amazon recommendation and multi-seed ablations | Reproduce the tiny model’s pre-migration Top-10 rankings on all 4,533 test examples |
| [**v0.3.0 · In development**](docs/experiments/adaptation-20261226/report.md) | Model extensions and LoRA | Compare quality and cost with full fine-tuning. Verify updates to new item semantic ID (SID) embeddings |
| v0.4.0 | Pipeline persistence and training recovery | Restore model, optimizer, and data position. Compare resumed and uninterrupted training |
| v0.5.0 | Budgeted parameter search | Isolate trials and select parameters using only validation data within a fixed budget |
| v0.6.0 | Retrieval-augmented generation (RAG) | Measure how retrieval affects answer and citation accuracy with the same generator |
| v0.7.0 | Preference learning (DPO) | Compare SFT and DPO on preference win rate and independent task quality |
| v0.8.0 | Generation efficiency and reasoning | Measure prefix caching, compare Best-of-N with a single pass, and study depth versus quality in looped transformers |
| v0.9.0 | Reinforcement learning and recommendation agents | Verify GRPO policy updates. Compare single-step and multi-step recommendation success and tool costs |
| **v1.0.0** | Stable release | Stabilize the Python API, CLI, config and artifact formats. Reproduce core recipes on supported devices |

## Quick start

Use Python 3.10+ (3.12 recommended) from the repository root. The tiny recipes run offline once dependencies are installed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[train]"

minillmlab doctor --device auto
minillmlab recipes
minillmlab run --recipe text_sft_tiny --output-dir outputs/lab/text
minillmlab verify outputs/lab/text
```

Use a fresh output directory for each run. Open `metrics.json` for validation results. Switch to `rec_sft_tiny` to check the recommendation workflow. Add `--adaptation lora` to try LoRA. See [model and generation settings](docs/framework-quickstart.md#模型适配与生成). Both tiny recipes use random weights for debugging.

| Amazon recipe | Data and budget |
|---|---|
| `rec_sft_local` | 24 training records and 2 updates for a local check |
| `rec_sft_baseline` | 3,000 frozen training records and 375 updates for baseline comparisons |

[Cache Qwen2.5-0.5B](docs/mac-running.md) before running the example below. By default, `run` trains and validates. Add `--evaluate-test` for final testing. Use `--dry-run` to preview the batch plan.

```bash
minillmlab run --recipe rec_sft_local --evaluate-test --output-dir outputs/lab/rec-local
minillmlab compare outputs/lab/rec-local --output-dir outputs/lab/rec-check
minillmlab alignment-ablation --dry-run
```

Tiny models have passed CPU and Apple MPS checks. NVIDIA CUDA device selection and preflight checks are implemented. Validation on NVIDIA hardware is pending.

<details>
<summary>Development tests and migration</summary>

See the [project structure](docs/project-structure.md) and [learning guide](docs/learning/README.md). Most guides and reports are in Chinese. Run the application and SID suites in separate processes to avoid OpenMP conflicts between PyTorch and FAISS.

```bash
python -m pip install -e ".[train,dev,faiss,sid]"
python -m pytest tests
python -m pytest sid_generation/tests
```

The `minimaconerec`, `minionerec`, and `python mac.py` commands still work. When migrating an existing environment, uninstall the old distributions before installing MiniLLMLab so their uninstallers cannot remove shared commands.

</details>

## Credits

MiniLLMLab builds on [MiniOneRec](https://github.com/AkaliKong/MiniOneRec). The original authors retain credit for their code and research. 楚然 (Churan) maintains [this project's extensions](docs/my-changes.md). See the [acknowledgements](ACKNOWLEDGEMENTS.md), [upstream README and citations](README.upstream.md), and [license](LICENSE).
