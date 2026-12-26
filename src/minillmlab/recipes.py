"""Bundled tiny and real-data recipes and an explicit implemented/planned track registry."""

import tempfile
from pathlib import Path

from .adaptation.config import adaptation_config
from .artifacts import digest, read_json, resolve_path, write_json
from .core import DatasetView
from .device import resolve_runtime
from .experiment import Experiment
from .inference import GenerationConfig
from .models import ModelLoader
from .pipeline import Pipeline
from .recommendation import RecommendationEvaluator
from .recommendation.catalog import Catalog
from .recommendation.config import load_config
from .recommendation.recipe import recommendation_pipeline
from .registry import components

TRACKS = {
    "foundations": {"name": "Foundations & Adaptation", "recipes": ["text_sft_tiny"],
                    "adaptations": ["full", "lora"], "planned": ["resumable training"]},
    "generative_recommendation": {"name": "Generative Rec-Agent",
                                  "recipes": ["rec_sft_tiny", "rec_sft_local", "rec_sft_baseline"],
                                  "planned": ["recommendation environment", "agent tools"]},
    "efficiency": {"name": "Generative Efficiency", "recipes": [],
                   "planned": ["quantization", "prefix caching", "speculative decoding"]},
    "decision_rl": {"name": "Decision & RL", "recipes": [], "planned": ["DPO", "GRPO", "PPO"]},
    "retrieval_memory": {"name": "Retrieval & Memory", "recipes": [],
                         "planned": ["BM25", "hybrid retrieval", "RAG"]},
    "reasoning": {"name": "Reasoning & Test-time Compute", "recipes": [],
                  "planned": ["Best-of-N", "self-consistency", "verifiers", "variable-depth looping"]},
}
RECIPES = {
    "text_sft_tiny": {"track": "foundations", "schema": "text", "profile": "tiny",
                       "description": "Offline synthetic text SFT; pipeline validation, not quality evidence"},
    "rec_sft_tiny": {"track": "generative_recommendation", "schema": "recommendation", "profile": "tiny",
                      "description": "Offline SID SFT and catalog decoding; pipeline validation"},
    "rec_sft_local": {"track": "generative_recommendation", "schema": "recommendation",
                      "profile": "local", "config": "mac_smoke",
                      "description": "Amazon SID smoke run with Qwen2.5-0.5B and Top-10 ranking"},
    "rec_sft_baseline": {"track": "generative_recommendation", "schema": "recommendation",
                         "profile": "full", "config": "mac_baseline",
                         "description": "Frozen 3000-row Amazon baseline, 375 updates, Top-10 ranking"},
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


def recipe_data(name, *, config=None, workspace=None, include_test=False):
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe: {name}")
    if "config" in RECIPES[name]:
        settings = recommendation_config(name, config=config, workspace=workspace)
        data = components.create("recommendation_builder").build(settings, include_test=include_test)
        return data.train, data.validation, data.test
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


def recommendation_config(name, *, config=None, workspace=None, output_dir=None, model=None,
                          device=None, dtype=None, attention=None, max_steps=None, seed=None,
                          adaptation=None, generation=None):
    """Keep YAML budgets and data seeds unless the caller explicitly overrides them."""
    overrides = {}
    if config is None and device is None:
        device = "auto"
    for key, value in (("device", device), ("dtype", dtype), ("attention", attention), ("seed", seed)):
        if value is not None:
            overrides[key] = value
    if max_steps is not None:
        overrides["training"] = {"max_steps": max_steps}
    settings = load_config(config or RECIPES[name]["config"], workspace, output_dir, overrides=overrides)
    # Replacing a model or an adaptation must not inherit fields of a different kind.
    source = settings["model"] if model is None else model
    spec = ModelLoader(source).spec.to_dict()
    for field in ("pretrained", "tokenizer"):
        if spec[field]:
            local = resolve_path(settings, spec[field])
            if local.is_dir():
                spec[field] = str(local.resolve())
    settings["model"] = spec["pretrained"] if isinstance(source, (str, Path)) else spec
    if adaptation is not None:
        settings["adaptation"] = adaptation_config(adaptation)
    if generation is not None:
        settings["generation"] = GenerationConfig.from_config(generation).get_params()
    return settings


def build_recipe(name, *, device=None, dtype=None, attention=None, max_steps=None, seed=None,
                 model=None, config=None, workspace=None, adaptation=None, generation=None):
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe: {name}")
    if "config" in RECIPES[name]:
        settings = recommendation_config(name, config=config, workspace=workspace, model=model,
                                         device=device, dtype=dtype, attention=attention,
                                         max_steps=max_steps, seed=seed, adaptation=adaptation,
                                         generation=generation)
        catalog = Catalog.load(resolve_path(settings, settings["data"]["index"]))
        return recommendation_pipeline(settings, catalog)
    if config is not None or workspace is not None:
        raise ValueError("Config and workspace options require a real-data recommendation recipe")
    device = device or "auto"
    dtype = dtype or "float32"
    attention = attention or "eager"
    max_steps = 2 if max_steps is None else max_steps
    seed = 42 if seed is None else seed
    recommendation = RECIPES[name]["schema"] == "recommendation"
    task = components.create(RECIPES[name]["schema"])
    catalog = {str(i): [f"<item_{i}>"] for i in range(3)} if recommendation else None
    estimator = components.create("sft", model=tiny_model(seed=seed) if model is None else model,
                    adaptation=adaptation, generation=generation,
                    device=device, dtype=dtype, attention=attention,
                    training={"max_steps": max_steps}, seed=seed, catalog=catalog)
    return Pipeline([("task", task), ("model", estimator)])


def run_recipe(name, output_dir, *, evaluate_test=False, **options):
    """Build and publish one experiment from the recipe registry."""
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe: {name}")
    if options.get("max_steps") is not None and options["max_steps"] < 1:
        raise ValueError("--max-steps must be positive")
    if "config" in RECIPES[name]:
        settings = recommendation_config(name, output_dir=output_dir, **options)
        resolve_runtime(settings["device"], settings["dtype"], settings["attention"], purpose="train")
        data = components.create("recommendation_builder").build(settings, include_test=evaluate_test)
        pipeline = recommendation_pipeline(settings, data.catalog)
        experiment = Experiment(pipeline, resolve_path(settings, settings["output_dir"]),
                                evaluator=RecommendationEvaluator(data.manifest))
        return experiment.run(data.train, validation=data.validation, final_test=data.test,
                              recipe={"name": name, "config": settings, "data": data.manifest})
    resolve_runtime(options.get("device") or "auto", options.get("dtype") or "float32",
                    options.get("attention") or "eager", purpose="train")
    pipeline = build_recipe(name, **options)
    train, validation, test = recipe_data(name)
    return Experiment(pipeline, output_dir).run(
        train, validation=validation, final_test=test if evaluate_test else None,
        recipe={"name": name})
