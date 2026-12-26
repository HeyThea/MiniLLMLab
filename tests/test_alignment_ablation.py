"""Verify task removal, frozen identities, observed budgets and the experiment runner."""

import argparse
import csv
import importlib.util
from pathlib import Path
import sys

import pytest

from minionerec.core.artifacts import digest, read_json, read_jsonl, write_json, write_jsonl
from minionerec.core.config import load_config, validate_config
from minionerec.data.prepare import prepare_data


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "alignment_runner", ROOT / "scripts" / "run_alignment_ablation.py")
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


def arguments(tmp_path, budget="matched_steps", seeds=None):
    return argparse.Namespace(output_root=str(tmp_path), budget=budget,
                              seeds=[42] if seeds is None else seeds, device="cpu", model=None)


@pytest.mark.parametrize("tasks", [[], "history_to_sid", ["unknown"], [True],
                                  ["history_to_sid", "history_to_sid"]])
def test_invalid_task_selection_fails_before_preparation(tasks):
    config = load_config()
    config["data"]["tasks"] = tasks
    with pytest.raises(ValueError, match="data.tasks"):
        validate_config(config)


@pytest.mark.parametrize("budget,steps", [
    ("matched_steps", [375, 375, 375]),
    ("matched_main", [125, 250, 375]),
])
def test_real_frozen_arms_have_identical_shared_records(tmp_path, budget, steps):
    _, jobs = runner.build_jobs(arguments(tmp_path, budget))
    runner.write_configs(jobs)
    prepared = [prepare_data(job.config) for job in jobs]
    audit = runner.audit_prepared(jobs)
    assert [job.config["training"]["max_steps"] for job in jobs] == steps
    assert [len(read_jsonl(path / "training.jsonl")) for path in prepared] == [1000, 2000, 3000]
    assert audit["shared"]["test_identity_sha256"]
    assert read_json(prepared[0] / "manifest.json")["test_rows"] == 4533
    if budget == "matched_main":
        assert [entry["nominal_epochs"] for entry in audit["jobs"]] == [1, 1, 1]
    else:
        assert [entry["planned_sample_exposures"] for entry in audit["jobs"]] == [3000] * 3
    legacy = load_config("mac_baseline", workspace=ROOT, output_dir=str(tmp_path / "legacy"))
    legacy_prepared = prepare_data(legacy)
    assert digest(legacy_prepared / "training.jsonl") == digest(prepared[-1] / "training.jsonl")
    before = digest(prepared[0] / "training.jsonl")
    jobs[0].config["data"]["tasks"].append("title_to_sid")
    with pytest.raises(ValueError, match="configuration"):
        prepare_data(jobs[0].config)
    assert digest(prepared[0] / "training.jsonl") == before


def test_runner_rejects_changed_shared_history_even_with_updated_artifact_hash(tmp_path):
    _, jobs = runner.build_jobs(arguments(tmp_path))
    for job in jobs:
        prepare_data(job.config)
    prepared = jobs[1].directory / "prepared"
    rows = read_jsonl(prepared / "training.jsonl")
    rows[0]["history"] = []
    write_jsonl(prepared / "training.jsonl", rows)
    manifest = read_json(prepared / "manifest.json")
    manifest["artifact_sha256"]["training.jsonl"] = digest(prepared / "training.jsonl")
    write_json(prepared / "manifest.json", manifest)
    with pytest.raises(ValueError, match="Shared training records"):
        runner.audit_prepared(jobs)


def test_model_seeds_do_not_change_frozen_data_seed_and_duplicate_seeds_fail(tmp_path):
    _, jobs = runner.build_jobs(arguments(tmp_path, seeds=[42, 43, 44]))
    assert [job.seed for job in jobs[:3]] == [42, 43, 44]
    assert {job.config["data_seed"] for job in jobs} == {42}
    with pytest.raises(ValueError, match="unique integers"):
        runner.build_jobs(arguments(tmp_path, seeds=[42, 42]))


def test_dry_run_creates_no_outputs(tmp_path, capsys):
    assert runner.main(["--dry-run", "--seeds", "42", "--output-root", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())
    output = capsys.readouterr().out
    assert "exposures=3000" in output
    assert output.count("minillmlab run --recipe rec_sft_baseline") == 3
    assert output.count("minillmlab evaluate-test --experiment") == 3
    assert "-m minionerec" not in output


def test_summary_groups_seeds_and_rejects_checkpoint_or_sample_mismatch(tmp_path):
    from minionerec.sid.catalog import Catalog
    from minionerec.data.prepare import sample_identity

    root, jobs = runner.build_jobs(arguments(tmp_path, seeds=[42, 43]))
    runner.write_configs(jobs)
    for job in jobs:
        prepared = prepare_data(job.config)
        metadata = read_json(prepared / "manifest.json")
        catalog = Catalog.load(prepared / "index.json")
        identities = sample_identity(read_jsonl(prepared / "testing.jsonl"))
        rows = []
        for position, identity in enumerate(identities):
            hit = ((job.arm == "b_bidirectional" and (position < len(identities) // 2)
                    == (job.seed == 42)) or (job.arm == "c_history_title" and job.seed == 42))
            candidates = [sid for sid in catalog.sids[:11] if sid != identity["target_sid"]][:10]
            if hit:
                candidates = [identity["target_sid"], *candidates[:9]]
            rows.append({**identity, "predicted_sids": candidates})
        write_jsonl(job.directory / "predictions.jsonl", rows)
        write_json(job.directory / "final_checkpoint" / "config.json", {})
        checkpoint = {"reference": str(job.directory / "final_checkpoint"), "files": {}}
        exposures = ({"history_to_sid": 3000} if job.arm == "a_main" else
                     {"history_to_sid": 1500, "sid_to_title": 750, "title_to_sid": 750}
                     if job.arm == "b_bidirectional" else job.task_rows)
        write_json(job.directory / "training_manifest.json", {
            "status": "complete", "config_sha256": digest(job.config_path),
            "prepared_manifest_sha256": digest(prepared / "manifest.json"),
            "model_source": {"reference": "test-fixture"}, "source": {}, "environment": {},
            "checkpoint": checkpoint, "timing": {"training_seconds": 1},
            "actual": {"optimizer_updates": 375, "sample_exposures": 3000,
                       "sample_exposures_by_task": exposures, "input_token_positions": 10000,
                       "supervised_token_positions": 1000, "actual_sid_positive_positions": 500},
        })
        write_json(job.directory / "sid_diagnostics.json", {
            "sid_token_ids": {"<a_0>": 1}, "base_embedding_sha256": "base",
            "sid_embedding_sha256": str(job.seed),
        })
        evaluation = job.config["evaluation"]
        write_json(job.directory / "evaluation_manifest.json", {
            "status": "complete", "catalog_sha256": catalog.fingerprint,
            "checkpoint": checkpoint, "prediction_sha256": digest(job.directory / "predictions.jsonl"),
            "test_identity_sha256": metadata["test_identity_sha256"], "sources": metadata["sources"],
            "protocol": {"metric_unit": "complete SID", "candidate_filter": "none",
                         "prompt_style": evaluation["prompt_style"],
                         "history_mode": evaluation["history_mode"],
                         "top_k": evaluation["top_k"], "num_beams": evaluation["num_beams"],
                         "cutoff_len": job.config["data"]["cutoff_len"]},
        })
    report = read_json(runner.summarize(root, jobs, "matched_steps") / "comparison.json")
    assert report["test_samples"] == 4533
    assert report["groups"]["a_main"]["metrics"]["HR@10"]["mean"] == 0
    assert report["groups"]["b_bidirectional"]["metrics"]["HR@10"]["mean"] == 0.5
    assert report["groups"]["c_history_title"]["metrics"]["HR@10"] == pytest.approx(
        {"mean": 0.5, "sample_standard_deviation": 2**-0.5})
    assert report["paired_differences"]["b_bidirectional_minus_a_main"]["metrics"]["HR@10"][
        "mean"] == 0.5
    manifest_path = jobs[0].directory / "evaluation_manifest.json"
    manifest = read_json(manifest_path)
    manifest["checkpoint"] = {"reference": "another-checkpoint"}
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="trained checkpoint/protocol"):
        runner.summarize(root, jobs, "matched_steps")
    manifest["checkpoint"] = read_json(jobs[0].directory / "training_manifest.json")["checkpoint"]
    write_json(manifest_path, manifest)
    rows = read_jsonl(jobs[0].directory / "predictions.jsonl")[:-1]
    write_jsonl(jobs[0].directory / "predictions.jsonl", rows)
    manifest["prediction_sha256"] = digest(jobs[0].directory / "predictions.jsonl")
    manifest["test_identity_sha256"] = runner.object_digest([
        {key: row[key] for key in ("sample_id", "user_id", "history", "target_sid")} for row in rows])
    write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="trained checkpoint/protocol"):
        runner.summarize(root, jobs, "matched_steps")


def test_real_tiny_training_records_only_active_tasks_and_equal_initial_embeddings(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
    from minionerec.training.sft import train

    base = tmp_path / "tiny-base"
    backend = Tokenizer(WordLevel({"[UNK]": 0, "[BOS]": 1, "[EOS]": 2}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]",
                                       bos_token="[BOS]", eos_token="[EOS]")
    tokenizer.save_pretrained(base)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
        bos_token_id=1, eos_token_id=2, pad_token_id=2,
    ))
    model.save_pretrained(base)
    index, items, source = tmp_path / "index.json", tmp_path / "items.json", tmp_path / "source.csv"
    write_json(index, {str(i): [f"<a_{i}>"] for i in range(4)})
    write_json(items, {str(i): {"title": f"Item {i}"} for i in range(4)})
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("user_id", "history_item_sid", "item_sid"))
        writer.writeheader()
        for i in range(8):
            writer.writerow({"user_id": str(i), "history_item_sid": f"['<a_{(i + 1) % 4}>']",
                             "item_sid": f"<a_{i % 4}>"})
    initializations = []
    for arm, (filename, _) in runner.ARMS.items():
        config = load_config(ROOT / "configs" / filename,
                             output_dir=str(tmp_path / arm))
        config.update(model=str(base), device="cpu", threads=1)
        config["data"].update(train=str(source), valid=str(source), test=str(source),
                              index=str(index), items=str(items), frozen_bundle=None,
                              samples_per_task=4, validation_samples=4, test_samples=4)
        config["training"].update(max_steps=1, gradient_accumulation_steps=2,
                                  warmup_steps=0, gradient_checkpointing=False)
        checkpoint = train(config)
        observed = read_json(checkpoint.parent / "training_manifest.json")["actual"]
        assert observed["optimizer_updates"] == 1
        assert observed["sample_exposures"] == 2
        assert sum(observed["sample_exposures_by_task"].values()) == 2
        assert set(observed["sample_exposures_by_task"]) <= set(config["data"]["tasks"])
        assert observed["input_token_positions"] > observed["supervised_token_positions"] > 0
        assert sum(observed["supervised_token_positions_by_task"].values()) == observed[
            "supervised_token_positions"]
        assert sum(observed["actual_sid_positive_positions_by_task"].values()) == observed[
            "actual_sid_positive_positions"]
        if arm == "a_main":
            assert observed["sample_exposures_by_task"] == {"history_to_sid": 2}
        initializations.append(read_json(checkpoint.parent / "sid_diagnostics.json")[
            "sid_embedding_sha256"])
    assert len(set(initializations)) == 1

def test_staged_group_verifies_training_test_and_parent_identity(tmp_path):
    from minillmlab import Experiment
    from minillmlab.recipes import run_recipe, tiny_model
    from minillmlab.recommendation.recipe import evaluate_test

    _, jobs = runner.build_jobs(arguments(tmp_path))
    job = jobs[0]
    job.config.update(threads=1, model=str(tiny_model(tmp_path / "tiny")))
    job.config["training"].update(max_steps=1, gradient_checkpointing=False, warmup_steps=0)
    job.config["data"].update(validation_samples=2, test_samples=2)
    runner.write_configs([job])
    prepare_data(job.config)
    run_recipe("rec_sft_baseline", job.experiment, config=job.config_path)
    before = digest(job.experiment / "experiment.json")
    assert "test" not in Experiment.verify(job.experiment)["datasets"]
    observed = runner.audit_training([job], "matched_steps")[(job.arm, job.seed)]
    evaluate_test(job.experiment, job.evaluation)
    assert digest(job.experiment / "experiment.json") == before
    rows, evidence, _, _ = runner.evaluation_evidence(job)
    assert len(rows) == 2 and evidence["checkpoint"] == observed["checkpoint"]
    test = Experiment.verify(job.evaluation)
    test["parent_sha256"] = "different"
    write_json(job.evaluation / "experiment.json", test)
    with pytest.raises(ValueError, match="match training experiment"):
        runner.evaluation_evidence(job)
    (job.experiment / "training.json").write_text("{}")
    with pytest.raises(ValueError, match="artifact changed"):
        runner.audit_training([job], "matched_steps")
