"""Generation policy, greedy text and constrained SID decoding."""

from types import SimpleNamespace

import pytest

from minillmlab.inference import (
    GenerationConfig,
    generate_text,
    generate_tokens,
    generation_metadata,
)
from minillmlab.recipes import tiny_model
from minillmlab.recommendation.catalog import Catalog
from minillmlab.recommendation.evaluation import generate_batch
from minillmlab.recommendation.initialization import extend_sid


def test_cache_policy_is_independent_of_training_configuration():
    model = SimpleNamespace(config=SimpleNamespace(use_cache=False))
    assert generation_metadata(model) == {"use_cache": True}
    assert generation_metadata(model, GenerationConfig(False)) == {"use_cache": False}
    model.config.supports_kv_cache = False
    assert generation_metadata(model) == {"use_cache": False}
    model = SimpleNamespace(supports_kv_cache=False)
    assert generation_metadata(model, GenerationConfig()) == {"use_cache": False}
    with pytest.raises(ValueError, match="use_cache"):
        generation_metadata(model, GenerationConfig(True))
    with pytest.raises(ValueError, match="use_cache"):
        GenerationConfig("false").validate()


def test_cache_equivalence_for_text_and_batched_catalog_beams(tmp_path, monkeypatch):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = tiny_model(tmp_path / "base")
    model = AutoModelForCausalLM.from_pretrained(base, attn_implementation="eager").eval()
    tokenizer = AutoTokenizer.from_pretrained(base)
    prompts = [[1, 15, 22], [1, 35]]
    calls = []
    original = model.generate

    def record(**kwargs):
        calls.append(kwargs["use_cache"])
        return original(**kwargs)

    monkeypatch.setattr(model, "generate", record)
    uncached = GenerationConfig(use_cache=False)
    tokens = generate_tokens(model, tokenizer, prompts, "cpu", max_new_tokens=4)
    without_cache = generate_tokens(model, tokenizer, prompts, "cpu", max_new_tokens=4,
                                    generation=uncached)
    assert torch.equal(tokens, without_cache)
    assert generate_text(model, tokenizer, prompts[0], "cpu", max_new_tokens=4) == (
        tokenizer.decode(tokens[0], skip_special_tokens=True).strip())

    catalog = Catalog({"a": ["<a>", "<x>"], "b": ["<b>", "<y>"], "c": ["<b>", "<z>"]})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        extend_sid(model, tokenizer, catalog)
    ranked = generate_batch(model, tokenizer, prompts, catalog, "cpu", top_k=2, num_beams=3)
    assert ranked == generate_batch(model, tokenizer, prompts, catalog, "cpu", top_k=2,
                                    num_beams=3, generation=uncached)
    assert len(ranked) == 2 and all(len(row) == 2 for row in ranked)
    assert calls == [True, False, True, True, False]


def test_looped_model_disables_cache_through_lora_and_catalog_beams(tmp_path):
    from minillmlab.adaptation import LoRA
    from minillmlab.device import resolve_runtime
    from minillmlab.models import ModelLoader, ModelSpec

    spec = ModelSpec(architecture="looped_qwen2", config={"num_loops": 2},
                     tokenizer=tiny_model(tmp_path / "base"))
    model, tokenizer = ModelLoader(spec).load(resolve_runtime("cpu"))
    catalog = Catalog({"a": ["<a>"], "b": ["<b>"], "c": ["<c>"]})
    initialized = extend_sid(model, tokenizer, catalog)
    adapted = LoRA().apply(model, token_ids=initialized["sid_token_ids"].values()).eval()
    assert generation_metadata(adapted) == {"use_cache": False}
    ranked = generate_batch(adapted, tokenizer, [[1, 8, 7], [1, 5]], catalog, "cpu",
                            top_k=2, num_beams=3)
    assert all(set(row) <= set(catalog.sids) for row in ranked)
    with pytest.raises(ValueError, match="use_cache"):
        generate_text(adapted, tokenizer, [1, 5], "cpu", max_new_tokens=4,
                      generation=GenerationConfig(True))
