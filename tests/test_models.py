"""Offline model construction and numerical checks for the recurrent fixture."""

import json
import subprocess
import sys

import pytest

from minillmlab.device import resolve_runtime
from minillmlab.models import ModelLoader, ModelSpec, parameter_stats
from minillmlab.recipes import tiny_model


def test_model_spec_is_cloneable_and_serializable(tmp_path):
    spec = ModelSpec(architecture="looped_qwen2", tokenizer=tmp_path, config={"num_loops": 2})
    settings = json.loads(json.dumps(spec.to_dict()))
    assert settings["tokenizer"] == str(tmp_path)
    restored = ModelLoader(settings)
    assert restored.spec.to_dict() == spec.to_dict()
    other = spec.clone()
    other.config["num_loops"] = 3
    assert restored.fingerprint()["spec_sha256"] == ModelLoader(spec).fingerprint()["spec_sha256"]
    assert restored.fingerprint()["spec_sha256"] != ModelLoader(other).fingerprint()["spec_sha256"]


@pytest.mark.parametrize("params", [
    {},
    {"pretrained": "", "architecture": "qwen2"},
    {"pretrained": "fixture", "config": {"vocab_size": 32}},
    {"architecture": "qwen2", "config": {}},
    {"architecture": "qwen2", "tokenizer": "fixture", "config": {"model_type": "other"}},
    {"architecture": "qwen2", "tokenizer": "fixture", "config": {"rank": object()}},
])
def test_invalid_spec_rejected_before_loading(params):
    with pytest.raises(ValueError):
        ModelLoader(params).validate()


def test_loader_preserves_path_and_checks_requested_architecture(tmp_path):
    runtime = resolve_runtime("cpu")
    path = tiny_model(tmp_path / "base")
    loader = ModelLoader(ModelSpec(pretrained=path, architecture="qwen2"))
    model, tokenizer = loader.load(runtime)
    assert loader.fingerprint()["files"] == ModelLoader(path).fingerprint()["files"]
    assert tokenizer.padding_side == "left"
    assert tokenizer.pad_token_id == tokenizer.eos_token_id
    assert model.config._attn_implementation == runtime.attention
    assert str(model.dtype) == f"torch.{runtime.parameter_dtype}"
    with pytest.raises(ValueError, match="architecture"):
        ModelLoader(ModelSpec(pretrained=path, architecture="looped_qwen2")).load(runtime)


def test_registered_architecture_loads_from_config_and_checkpoint(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    class LocalConfig(Qwen2Config):
        model_type = "minillmlab_test_qwen2"

    class LocalModel(Qwen2ForCausalLM):
        config_class = LocalConfig

    runtime = resolve_runtime("cpu")
    path = tiny_model(tmp_path / "base")
    architecture = LocalConfig.model_type
    ModelLoader.register(architecture, LocalConfig, LocalModel)
    with pytest.raises(ValueError, match="duplicate"):
        ModelLoader.register(architecture, LocalConfig, LocalModel)
    spec = ModelSpec(architecture=architecture, tokenizer=path,
                     config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                 num_attention_heads=2, num_key_value_heads=1))
    model, tokenizer = ModelLoader(spec).load(runtime)
    assert isinstance(model, LocalModel)
    assert model.config.vocab_size == len(tokenizer)
    saved = tmp_path / "custom"
    model.save_pretrained(saved)
    tokenizer.save_pretrained(saved)
    assert isinstance(ModelLoader(saved).load(runtime)[0], LocalModel)


def test_looped_block_matches_independent_layers_and_sums_gradients(tmp_path):
    import torch

    tokenizer = tiny_model(tmp_path / "base")
    runtime = resolve_runtime("cpu")
    loops = 3
    spec = ModelSpec(architecture="looped_qwen2", tokenizer=tokenizer, config={"num_loops": loops})
    looped, _ = ModelLoader(spec).load(runtime)
    assert looped.supports_kv_cache is looped.config.supports_kv_cache is False
    assert parameter_stats(looped) == parameter_stats(ModelLoader(tokenizer).load(runtime)[0])
    assert len(looped.model.layers) == 1
    block = looped.model.layers[0].block

    reference = ModelSpec(architecture="qwen2", tokenizer=tokenizer,
                          config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=loops,
                                      num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True))
    unrolled, _ = ModelLoader(reference).load(runtime)
    unrolled.model.embed_tokens.load_state_dict(looped.model.embed_tokens.state_dict())
    unrolled.model.norm.load_state_dict(looped.model.norm.state_dict())
    for layer in unrolled.model.layers:
        layer.load_state_dict(block.state_dict())

    tokens = torch.tensor([[1, 16, 17, 4, 2]])
    observed = looped(tokens, labels=tokens)
    expected = unrolled(tokens, labels=tokens, use_cache=False)
    torch.testing.assert_close(observed.logits, expected.logits)
    observed.loss.backward()
    expected.loss.backward()
    for name, value in block.named_parameters():
        gradient = sum(layer.get_parameter(name).grad for layer in unrolled.model.layers)
        torch.testing.assert_close(value.grad, gradient)
    with pytest.raises(ValueError, match="KV cache"):
        looped(tokens, use_cache=True)


def test_looped_checkpoint_reloads_in_new_process(tmp_path):
    import torch

    path = tmp_path / "checkpoint"
    tokenizer = tiny_model(tmp_path / "base")
    spec = ModelSpec(architecture="looped_qwen2", tokenizer=tokenizer, config={"num_loops": 3})
    model, tokens = ModelLoader(spec).load(resolve_runtime("cpu"))
    model.save_pretrained(path)
    tokens.save_pretrained(path)
    script = """
import json, sys, torch
from minillmlab.device import resolve_runtime
from minillmlab.models import ModelLoader
model, _ = ModelLoader(sys.argv[1]).load(resolve_runtime("cpu"))
assert model.config.num_loops == 3 and not model.config.supports_kv_cache
print(json.dumps(model(torch.tensor([[1, 7, 2]])).logits.tolist()))
"""
    result = subprocess.run([sys.executable, "-c", script, str(path)], check=True,
                            capture_output=True, text=True)
    torch.testing.assert_close(torch.tensor(json.loads(result.stdout)),
                               model(torch.tensor([[1, 7, 2]])).logits)


@pytest.mark.parametrize("config", [{"num_loops": 0}, {"num_loops": True}, {"num_hidden_layers": 2}])
def test_looped_fixture_rejects_unsupported_depth(config):
    from minillmlab.models.looped import LoopedQwen2Config
    with pytest.raises(ValueError):
        LoopedQwen2Config(**config)
