"""Bundled offline recipes and an explicit implemented/planned track registry."""

import tempfile
from pathlib import Path

from minionerec.core.artifacts import digest, read_json, write_json
from .core import DatasetView
from .pipeline import Pipeline
from .sft import SFT
from .tasks import RecommendationTask, TextTask

TRACKS = {
    "foundations": {"name": "Foundations & Adaptation", "recipes": ["text_sft_tiny"],
                    "planned": ["LoRA", "resumable training"]},
    "generative_recommendation": {"name": "Generative Rec-Agent", "recipes": ["rec_sft_tiny"],
                                  "planned": ["recommendation environment", "agent tools"]},
    "efficiency": {"name": "Generative Efficiency", "recipes": [],
                   "planned": ["quantization", "prefix caching", "speculative decoding"]},
    "decision_rl": {"name": "Decision & RL", "recipes": [], "planned": ["DPO", "GRPO", "PPO"]},
    "retrieval_memory": {"name": "Retrieval & Memory", "recipes": [],
                         "planned": ["BM25", "hybrid retrieval", "RAG"]},
    "reasoning": {"name": "Reasoning & Test-time Compute", "recipes": [],
                  "planned": ["Best-of-N", "self-consistency", "verifiers"]},
}
RECIPES = {
    "text_sft_tiny": {"track": "foundations", "schema": "text", "profile": "tiny",
                       "description": "Offline synthetic text SFT; pipeline validation, not quality evidence"},
    "rec_sft_tiny": {"track": "generative_recommendation", "schema": "recommendation", "profile": "tiny",
                      "description": "Offline SID SFT and catalog decoding; pipeline validation"},
}


def tiny_model(path=None, *, seed=42):
    """Create a deterministic 1-layer Qwen2 and byte tokenizer without downloads."""
    path = (Path(path) if path is not None else
            Path.home() / f".cache/minillmlab/tiny-qwen2-byte-v1-seed{seed}")
    if path.exists():
        saved = read_json(path / "tiny_model.json")
        if saved["seed"] != seed:
            raise ValueError("Tiny model seed differs from the cached model")
        if any(digest(path / name) != checksum for name, checksum in saved["files"].items()):
            raise ValueError("Cached tiny model changed")
        return path
    import torch
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        staging = Path(temporary) / "model"
        vocabulary = {token: index for index, token in enumerate(
            ["[UNK]", "[BOS]", "[EOS]"] + sorted(pre_tokenizers.ByteLevel.alphabet()))}
        backend = Tokenizer(models.BPE(vocabulary, [], unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                             bos_token="[BOS]", eos_token="[EOS]", pad_token="[EOS]")
        tokenizer.save_pretrained(staging)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            Qwen2ForCausalLM(Qwen2Config(
                vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
                num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                max_position_embeddings=1024, tie_word_embeddings=True,
                bos_token_id=1, eos_token_id=2, pad_token_id=2,
            )).save_pretrained(staging)
        write_json(staging / "tiny_model.json", {
            "seed": seed, "kind": "random tiny model; no pretrained language knowledge",
            "files": {p.name: digest(p) for p in staging.iterdir() if p.is_file()}})
        staging.rename(path)
    return path


def recipe_data(name):
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe: {name}")
    schema = RECIPES[name]["schema"]
    datasets = []
    for role, count, offset in (("train", 8, 0), ("validation", 2, 8), ("test", 2, 10)):
        rows = []
        for index in range(offset, offset + count):
            row = {"sample_id": f"example:{index}", "source_id": f"event:{index}"}
            if schema == "text":
                row.update(input=["say yes", "say no"][index % 2], target=["yes", "no"][index % 2])
            else:
                row.update(task="history_to_sid", history=[f"<item_{index % 3}>"],
                           target=f"<item_{(index + 1) % 3}>")
            rows.append(row)
        datasets.append(DatasetView(rows, role=role, schema=schema))
    return tuple(datasets)


def build_recipe(name, *, device="auto", dtype="float32", attention="eager",
                 max_steps=2, seed=42, model=None):
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe: {name}")
    recommendation = RECIPES[name]["schema"] == "recommendation"
    task = RecommendationTask() if recommendation else TextTask()
    catalog = {str(i): [f"<item_{i}>"] for i in range(3)} if recommendation else None
    estimator = SFT(str(model) if model is not None else str(tiny_model(seed=seed)),
                    device=device, dtype=dtype, attention=attention,
                    training={"max_steps": max_steps}, seed=seed, catalog=catalog)
    return Pipeline([("task", task), ("model", estimator)])
