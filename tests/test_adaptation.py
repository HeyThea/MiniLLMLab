"""PEFT, selected vocabulary rows and standalone inference checkpoints."""

import pytest

from minillmlab.adaptation import FullFineTuning, LoRA, trainable_groups


def tiny_model(tied=True):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=24, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tied,
        use_cache=False, attn_implementation="eager"))


@pytest.mark.parametrize("options", [
    {"rank": True}, {"rank": 0}, {"alpha": -1}, {"dropout": float("nan")},
    {"dropout": 1}, {"target_modules": "q_proj"}, {"target_modules": ["", "v_proj"]},
    {"target_modules": ["q_proj", "q_proj"]},
])
def test_invalid_lora_configuration(options):
    with pytest.raises(ValueError, match="LoRA"):
        LoRA(**options).validate()


def test_invalid_target_or_token_rows_rejected_before_injection():
    base = tiny_model()
    with pytest.raises(ValueError, match="not found"):
        LoRA(target_modules=["q_proj", "missing"]).apply(base)
    for ids in [[2, 2], [-1], [24]]:
        with pytest.raises(ValueError, match="token IDs"):
            LoRA().apply(base, token_ids=ids)
    assert not getattr(base, "peft_config", None)
    adapted = LoRA().apply(base)
    with pytest.raises(ValueError, match="already"):
        LoRA().apply(adapted)


def test_full_unfreezes_all_physical_parameters():
    base = tiny_model().requires_grad_(False)
    model = FullFineTuning().apply(base)
    assert trainable_groups(model) == {
        "lora": 0, "tokens": 0, "other": sum(p.numel() for p in base.parameters())}


def test_repeated_block_uses_one_set_of_adapters():
    import torch

    from minillmlab.models.looped import LoopedQwen2Config, LoopedQwen2ForCausalLM

    bad = tiny_model()
    bad.model.layers.append(bad.model.layers[0])
    with pytest.raises(ValueError, match="Register shared LoRA target"):
        LoRA().apply(bad)

    base = LoopedQwen2ForCausalLM(LoopedQwen2Config(num_loops=3, vocab_size=24))
    model = LoRA(rank=4, dropout=0.0).apply(base, token_ids=[21, 22])
    assert trainable_groups(model) == {"lora": 4 * (32 + 32 + 32 + 16), "tokens": 64, "other": 0}
    layer = base.model.layers[0].block.self_attn.q_proj
    calls = []
    handle = layer.register_forward_hook(lambda module, *args: calls.append(module))
    tokens = torch.tensor([[1, 2, 21, 22, 3]])
    model(tokens, labels=tokens).loss.backward()
    handle.remove()
    assert calls == [layer] * 3
    assert layer.lora_B["default"].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("tied,token_ids", [(True, []), (True, [19, 23]), (False, [19, 23])])
def test_lora_updates_only_adapters_and_selected_rows_then_roundtrips(tmp_path, tied, token_ids):
    import torch
    from safetensors.torch import load_file
    from transformers import AutoModelForCausalLM

    base = tiny_model(tied)
    initial = {key: value.clone() for key, value in base.state_dict().items()}
    policy = LoRA(rank=4, alpha=8, dropout=0.0)
    model = policy.apply(base, token_ids=token_ids, gradient_checkpointing=True)
    model.gradient_checkpointing_enable()
    model.train()
    groups = trainable_groups(model)
    assert groups["lora"] == 4 * ((16 + 16) + (16 + 8))
    assert groups["tokens"] == len(token_ids) * 16 * (1 if tied else 2)
    assert groups["other"] == 0
    before = {k: p.detach().clone() for k, p in model.named_parameters() if ".lora_B." in k}
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    x = torch.tensor([[1, 2, 19, 23, 3]])
    model(input_ids=x, labels=x).loss.backward()
    optimizer.step()
    assert before and all(not torch.equal(v, model.get_parameter(k)) for k, v in before.items())
    model.eval()
    for name, module in [("model.embed_tokens", model.get_input_embeddings()),
                         ("lm_head", model.get_output_embeddings())]:
        old = initial[name + ".weight"]
        changed = (module.weight != old).any(dim=1).nonzero().flatten().tolist()
        assert changed == token_ids
    expected = model(input_ids=x).logits
    checkpoint = tmp_path / "checkpoint"
    policy.save(model, checkpoint)
    policy.save(model, tmp_path / "again")
    assert torch.equal(expected, model(input_ids=x).logits)
    assert trainable_groups(model) == groups
    saved = load_file(checkpoint / "adapter" / "adapter_model.safetensors")
    assert sum(t.numel() for t in saved.values()) == sum(groups.values())
    frozen = AutoModelForCausalLM.from_pretrained(checkpoint, attn_implementation="eager")
    assert frozen.state_dict().keys() == initial.keys()
    assert all(torch.equal(v, initial[k]) for k, v in frozen.state_dict().items())
    restored = policy.load(frozen, checkpoint)
    assert torch.equal(expected, restored(input_ids=x).logits)
    assert not any(p.requires_grad for p in restored.parameters())
