"""Protect both SFT entry points from repeating native SID initialization."""

from copy import deepcopy
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from minionerec.sid.catalog import Catalog
from minionerec.sid.initialization import extend_sid, tensor_digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sft import initialize_sid_embeddings


class Tokenizer:
    def __init__(self, size=14):
        self.vocab = {f"base_{i}": i for i in range(size)}
        self.vocab_reads = 0

    def __len__(self):
        return len(self.vocab)

    def get_vocab(self):
        self.vocab_reads += 1
        return self.vocab

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def add_tokens(self, tokens):
        before = len(self)
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)
        return len(self) - before

    def add_special_tokens(self, value):
        return self.add_tokens(value["additional_special_tokens"])


def model(tied, initializer_range):
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=16, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2,
        tie_word_embeddings=tied, initializer_range=initializer_range,
    ))


@pytest.mark.parametrize("tied", [True, False])
@pytest.mark.parametrize("initializer_range", [0.02, 0.05])
@pytest.mark.parametrize("entry_point,dtype", [
    ("root", torch.float32), ("root", torch.bfloat16),
    ("cli_all_new", torch.float32), ("cli_reuse", torch.float32),
])
def test_sid_rows_keep_first_native_draw_and_random_state(
        monkeypatch, tied, initializer_range, dtype, entry_point):
    torch.manual_seed(42)
    qwen = model(tied, initializer_range).to(dtype=dtype)
    tokenizer = Tokenizer()
    original_input = qwen.get_input_embeddings().weight.detach().clone()
    original_output = qwen.get_output_embeddings().weight.detach().clone()
    resize = qwen.resize_token_embeddings
    native_initialize = qwen._init_weights
    observed, initialized_modules = {}, []

    def observe_native(module):
        initialized_modules.append(type(module))
        native_initialize(module)

    def observe_resize(*args, **kwargs):
        observed["resize_calls"] = observed.get("resize_calls", 0) + 1
        result = resize(*args, **kwargs)
        observed["input"] = qwen.get_input_embeddings().weight.detach().clone()
        observed["output"] = qwen.get_output_embeddings().weight.detach().clone()
        observed["rng"] = torch.get_rng_state().clone()
        return result

    monkeypatch.setattr(qwen, "_init_weights", observe_native)
    monkeypatch.setattr(qwen, "resize_token_embeddings", observe_resize)
    tokens = sorted(f"<sid_{i}>" for i in range(560))
    if entry_point == "root":
        assert initialize_sid_embeddings(qwen, tokenizer, tokens) == 16
    else:
        layout = "reuse" if entry_point == "cli_reuse" else "all_new"
        audit = extend_sid(qwen, tokenizer, Catalog({"0": tokens}), layout)
        assert tokenizer.vocab_reads == 1
        assert audit["new_embedding_rows"] == (558 if layout == "reuse" else 560)
        assert audit["reused_embedding_rows"] == (2 if layout == "reuse" else 0)
    inputs, outputs = qwen.get_input_embeddings().weight, qwen.get_output_embeddings().weight
    assert observed["resize_calls"] == 1
    assert initialized_modules.count(torch.nn.Embedding) == 1
    assert initialized_modules.count(torch.nn.Linear) == (0 if tied else 1)
    assert torch.equal(inputs, observed["input"])
    assert torch.equal(outputs, observed["output"])
    assert torch.equal(torch.get_rng_state(), observed["rng"])
    assert torch.equal(inputs[:16], original_input)
    assert torch.equal(outputs[:16], original_output)
    first_sid_id = 14 if entry_point == "cli_reuse" else 16
    assert [tokenizer.vocab[token] for token in tokens] == list(range(first_sid_id, first_sid_id + 560))
    assert 0.019 < inputs[16:].float().std().item() < 0.021
    assert 0.019 < outputs[16:].float().std().item() < 0.021
    assert qwen.config.initializer_range == initializer_range
    assert (inputs.data_ptr() == outputs.data_ptr()) == tied


@pytest.mark.parametrize("entry_point", ["root", "cli"])
def test_native_initializer_setting_is_restored_on_resize_failure(monkeypatch, entry_point):
    qwen = model(True, 0.05)

    def fail_resize(*args, **kwargs):
        raise RuntimeError("resize failed")

    monkeypatch.setattr(qwen, "resize_token_embeddings", fail_resize)
    with pytest.raises(RuntimeError, match="resize failed"):
        if entry_point == "root":
            initialize_sid_embeddings(qwen, Tokenizer(), ["<sid_0>"])
        else:
            extend_sid(qwen, Tokenizer(), Catalog({"0": ["<sid_0>"]}))
    assert qwen.config.initializer_range == 0.05


@pytest.mark.parametrize("tied", [True, False])
def test_default_cli_initialization_exactly_matches_root_sft(tied):
    torch.manual_seed(42)
    root_model = model(tied, 0.05)
    cli_model = deepcopy(root_model)
    root_tokenizer, cli_tokenizer = Tokenizer(), Tokenizer()
    catalog = Catalog({"0": [f"<sid_{i}>" for i in range(560)]})
    initial_random_state = torch.get_rng_state().clone()
    initialize_sid_embeddings(root_model, root_tokenizer, catalog.tokens)
    root_random_state = torch.get_rng_state().clone()
    torch.set_rng_state(initial_random_state)
    audit = extend_sid(cli_model, cli_tokenizer, catalog)
    assert cli_tokenizer.get_vocab() == root_tokenizer.get_vocab()
    assert torch.equal(cli_model.get_input_embeddings().weight, root_model.get_input_embeddings().weight)
    assert torch.equal(cli_model.get_output_embeddings().weight, root_model.get_output_embeddings().weight)
    assert torch.equal(torch.get_rng_state(), root_random_state)
    assert audit["sid_embedding_sha256"] == tensor_digest(root_model.get_input_embeddings().weight[16:])
    assert cli_model.config.initializer_range == root_model.config.initializer_range == 0.05


@pytest.mark.parametrize("standard_deviation", [0.01, 0.035])
def test_cli_native_initialization_honors_configured_standard_deviation(monkeypatch, standard_deviation):
    torch.manual_seed(42)
    qwen = model(False, 0.05)
    resize = qwen.resize_token_embeddings
    observed = {}

    def observe_resize(*args, **kwargs):
        observed["initializer_range"] = qwen.config.initializer_range
        result = resize(*args, **kwargs)
        observed["rng"] = torch.get_rng_state().clone()
        return result

    monkeypatch.setattr(qwen, "resize_token_embeddings", observe_resize)
    audit = extend_sid(qwen, Tokenizer(), Catalog({"0": [f"<sid_{i}>" for i in range(560)]}),
                       standard_deviation=standard_deviation)
    assert observed["initializer_range"] == standard_deviation
    assert torch.equal(torch.get_rng_state(), observed["rng"])
    assert audit["requested_standard_deviation"] == standard_deviation
    assert audit["observed_sid_standard_deviation"] == pytest.approx(standard_deviation, rel=0.02)
    assert qwen.get_output_embeddings().weight[16:].std().item() == pytest.approx(
        standard_deviation, rel=0.02)
    assert qwen.config.initializer_range == 0.05
