"""Meaningful device, SID, prompt, metric and real CLI contracts."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from minionerec.core.config import load_config, validate_config
from minionerec.core.device import resolve_device
from minionerec.data.tasks import encode_record, parse_history, recommendation_prompt
from minionerec.evaluation.metrics import paired_difference, ranking_metrics
from minionerec.sid.catalog import Catalog
from minionerec.sid.initialization import extend_sid


class Tokenizer:
    bos_token_id = None
    eos_token_id = 1

    def __init__(self, size=16):
        self.vocab = {f"t{i}": i for i in range(size)}

    def __len__(self):
        return len(self.vocab)

    def get_vocab(self):
        return self.vocab

    def add_tokens(self, tokens):
        before = len(self)
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self)
        return len(self) - before

    def add_special_tokens(self, value):
        return self.add_tokens(value["additional_special_tokens"])

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def encode(self, text, add_special_tokens=True):
        import re
        if text.startswith("<"):
            return [self.vocab[token] for token in re.findall(r"<[^<>]+>", text)] + [2]
        return [3] * max(1, len(text) // 4)


def test_prompt_shared_between_training_and_inference():
    from minionerec.data.tasks import task_prompt
    history = ["<a_0><b_1><c_2>"]
    assert task_prompt({"task": "history_to_sid", "history": history}) == recommendation_prompt(history)
    assert history[0] in recommendation_prompt(history)[1]
    assert recommendation_prompt(history) != recommendation_prompt(history, "legacy_eval")


def test_history_parser_rejects_expressions_and_preserves_empty_history():
    assert parse_history("[]") == []
    with pytest.raises(ValueError):
        parse_history("__import__('os').getcwd()")
    with pytest.raises(ValueError):
        parse_history("[1]")


def test_labels_preserve_target_and_mask_only_context():
    tokenizer = Tokenizer()
    tokenizer.add_tokens(["<a_0>", "<b_1>"])
    record = {"task": "history_to_sid", "history": [], "target": "<a_0><b_1>", "sample_id": "train:1"}
    encoded = encode_record(tokenizer, record, 12)
    labels = encoded["labels"]
    assert len(labels) == 12
    assert labels[-4:] == [16, 17, 2, 1]
    assert labels[:-4] == [-100] * 8


@pytest.mark.parametrize("layout,new,reused", [("all_new", 4, 0), ("reuse", 0, 4)])
def test_sid_layout_preserves_base_rows_and_separates_added_token_count(layout, new, reused):
    torch.manual_seed(42)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2))
    tokenizer = Tokenizer(16)
    catalog = Catalog({"0": ["<a_0>", "<b_0>"], "1": ["<a_1>", "<b_1>"]})
    before = model.get_input_embeddings().weight.detach().clone()
    audit = extend_sid(model, tokenizer, catalog, layout)
    assert torch.equal(before, model.get_input_embeddings().weight[:20])
    assert audit["new_embedding_rows"] == new
    assert audit["reused_embedding_rows"] == reused
    assert audit["sid_tokens_added"] == 4
    if layout == "all_new":
        assert min(audit["sid_token_ids"].values()) == 20
        assert 0.015 < audit["observed_sid_standard_deviation"] < 0.025


def test_prefix_catalog_uses_actual_sequence_length_and_records_collisions():
    tokenizer = Tokenizer()
    catalog = Catalog({"0": ["<a_0>", "<b_0>", "<c_0>", "<d_0>"],
                       "1": ["<a_0>", "<b_0>", "<c_0>", "<d_0>"]})
    tokenizer.add_tokens(catalog.tokens)
    allowed, length = catalog.allowed_prefixes(tokenizer)
    assert length == 6  # four SID tokens, newline and EOS
    sequence = tokenizer.encode(catalog.sids[0], False) + [1]
    assert all(token in allowed[tuple(sequence[:i])] for i, token in enumerate(sequence))
    assert catalog.diagnostics()["collision_groups"] == 1


def test_metrics_zero_and_sixth_rank_match_full_formula():
    rows = [{"sample_id": str(i), "target_sid": "target",
             "predicted_sids": ["a", "b", "c", "d", "e", "target"] if i == 0 else ["other"]}
            for i in range(128)]
    metrics = ranking_metrics(rows)
    assert metrics["HR@1"] == 0
    assert metrics["HR@10"] == 1 / 128
    import math
    assert metrics["NDCG@10"] == pytest.approx(1 / (128 * math.log2(7)))
    assert metrics["diagnostics"]["distinct_hit_sids"] == 1


def test_paired_metrics_reject_different_targets_and_samples():
    left = [{"sample_id": "1", "target_sid": "a", "predicted_sids": ["a"]}]
    right = [{"sample_id": "2", "target_sid": "a", "predicted_sids": ["a"]}]
    with pytest.raises(ValueError):
        paired_difference(left, right)
    right[0].update(sample_id="1", target_sid="b")
    with pytest.raises(ValueError):
        paired_difference(left, right)


def test_invalid_config_fails_before_loading_a_model():
    config = load_config()
    config["evaluation"]["num_beams"] = 2
    with pytest.raises(ValueError):
        validate_config(config)
    config = load_config()
    config["training"]["max_steps"] = 0
    with pytest.raises(ValueError):
        validate_config(config)


def test_fractional_sid_loss_masks_context_and_has_correct_gradient():
    from minionerec.training.sft import weighted_token_loss
    logits = torch.tensor([[[0., 1., 2.], [2., 0., 1.], [1., 2., 0.], [0., 0., 0.]],
                           [[1., 0., 2.], [0., 2., 1.], [2., 1., 0.], [0., 0., 0.]]],
                          requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 1], [-100, -100, 2, 1]])
    loss = weighted_token_loss(logits, labels, torch.tensor([1, 2]), {2}, 0.5)
    expected = sum(weight * -torch.log_softmax(logits[row, position], -1)[target]
                   for row, position, target, weight in (
                       (0, 1, 2, 0.5), (0, 2, 1, 1), (1, 1, 2, 1), (1, 2, 1, 2))) / 4.5
    assert loss.detach().item() == pytest.approx(expected.detach().item())
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert torch.equal(logits.grad[:, 0], torch.zeros_like(logits.grad[:, 0]))
    assert torch.equal(logits.grad[:, -1], torch.zeros_like(logits.grad[:, -1]))


@pytest.fixture
def prediction_case(tmp_path):
    import csv
    from minionerec.core.artifacts import digest, object_digest, write_json, write_jsonl
    from minionerec.data.prepare import read_interactions, sample_identity
    config = load_config(workspace=tmp_path)
    catalog = Catalog({"0": ["<a_0>"], "1": ["<a_1>"], "2": ["<a_2>"]})
    index = tmp_path / "index.json"
    write_json(index, catalog.mapping)
    source = tmp_path / "source.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["user_id", "history_item_sid", "item_sid"])
        writer.writeheader()
        for i in range(3):
            writer.writerow({"user_id": str(i), "history_item_sid": "[]",
                             "item_sid": f"<a_{i}>"})
    config["data"].update(index=str(index), test=str(source), train=str(source))
    identities = sample_identity(read_interactions(source, "test", catalog))

    def create(name, selected=None, style="shared"):
        selected = identities if selected is None else selected
        output = tmp_path / name
        prediction = output / "predictions.jsonl"
        write_jsonl(prediction, [{**row, "predicted_sids": ["<a_0>", "<a_1>"]}
                                for row in selected])
        write_json(output / "evaluation_manifest.json", {
            "status": "complete", "catalog_sha256": catalog.fingerprint,
            "prediction_sha256": digest(prediction),
            "test_identity_sha256": object_digest(selected),
            "sources": {"test": {"sha256": digest(source)}},
            "protocol": {"metric_unit": "complete SID", "candidate_filter": "none",
                         "prompt_style": style, "history_mode": "original",
                         "top_k": 2, "num_beams": 2, "cutoff_len": 256}})
        return output
    return config, create, identities


def test_prediction_verification_rejects_tampering(prediction_case):
    from minionerec.core.artifacts import read_jsonl, write_jsonl
    from minionerec.evaluation.runner import load_verified_predictions
    config, create, _ = prediction_case
    output = create("valid")
    assert len(load_verified_predictions(output, config)[0]) == 3
    rows = read_jsonl(output / "predictions.jsonl")
    rows[0]["predicted_sids"] = ["<a_2>", "<a_1>"]
    write_jsonl(output / "predictions.jsonl", rows)
    with pytest.raises(ValueError, match="checksum"):
        load_verified_predictions(output, config)


def test_existing_run_configuration_is_preserved_on_rejected_reuse(tmp_path):
    from minionerec.core.artifacts import start_run
    config = load_config(workspace=tmp_path, output_dir="run")
    output, _ = start_run(config, "train")
    before = (output / "train_config.yaml").read_bytes()
    config["seed"] += 1
    with pytest.raises(ValueError, match="choose a new output"):
        start_run(config, "train")
    assert (output / "train_config.yaml").read_bytes() == before


def test_compare_rejects_sample_and_prompt_mismatch(prediction_case, tmp_path):
    from minionerec.evaluation.compare import compare
    config, create, identities = prediction_case
    first = create("first")
    second = create("second", identities[:2])
    with pytest.raises(ValueError, match="identical ordered samples"):
        compare([first, second], config, tmp_path / "comparison")
    second = create("different-prompt", style="legacy_eval")
    with pytest.raises(ValueError, match="identical candidate and prompt"):
        compare([first, second], config, tmp_path / "comparison")


def test_real_cli_runs_from_outside_checkout(tmp_path):
    for args in (["--help"], ["doctor", "--device", "cpu"], ["sid", "--method", "prq", "--", "--help"]):
        result = subprocess.run([sys.executable, "-m", "minionerec", *args], cwd=tmp_path,
                                text=True, capture_output=True)
        assert result.returncode == 0, result.stderr
        if args[0] == "doctor":
            assert json.loads(result.stdout)["device"] == "cpu"


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Real MPS hardware required")
def test_cpu_mps_forward_parity():
    torch.manual_seed(42)
    model = GPT2LMHeadModel(GPT2Config(vocab_size=20, n_embd=16, n_layer=1, n_head=2)).eval()
    tokens = torch.tensor([[2, 3, 4, 5]])
    with torch.no_grad():
        cpu = model(tokens).logits
        mps = model.to(resolve_device("mps"))(tokens.to("mps")).logits.cpu()
    assert torch.allclose(cpu, mps, atol=2e-5, rtol=2e-5)
