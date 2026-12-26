"""Regression checks for migration of the existing SID protocol into Experiment."""

from pathlib import Path

import pytest
import yaml

from minillmlab import Experiment, RecommendationBuilder
from minillmlab.cli import main
from minillmlab.recipes import build_recipe, recommendation_config, tiny_model
from minionerec.core.artifacts import read_json, read_jsonl
from minionerec.data.prepare import prepare_data
from minionerec.evaluation.compare import compare
from minionerec.evaluation.runner import evaluate
from minionerec.training.sft import train

ROOT = Path(__file__).resolve().parents[1]


def test_frozen_baseline_preserves_ids_and_budget(tmp_path):
    settings = recommendation_config("rec_sft_baseline", workspace=ROOT, output_dir=tmp_path,
                                     device="cpu", seed=44)
    data = RecommendationBuilder().build(settings, include_test=True)
    legacy = prepare_data(settings)
    frozen = read_json(ROOT / settings["data"]["frozen_bundle"] / "manifest.json")
    expected = frozen["main_selection"]["source_row_numbers_1_based"]
    assert settings["training"]["max_steps"] == 375
    assert settings["seed"] == 44 and settings["data_seed"] == 42
    assert data.manifest["task_rows"] == {
        "history_to_sid": 1000, "history_to_title": 1000, "sid_to_title": 500, "title_to_sid": 500,
    }
    assert len(data.validation) == 128 and len(data.test) == 4533
    assert [sid for sid, _ in data.train.identities[:1000]] == [
        f"history_to_sid:train:{position}" for position in expected]
    assert [source for _, source in data.train.identities[:1000]] == [
        source for _, source in data.train.identities[-1000:]]
    ids = read_json(legacy / "sample_ids.json")
    for view, key in ((data.train, "training"), (data.validation, "validation"), (data.test, "testing")):
        assert [sample for sample, _ in view.identities] == ids[key]
    assert data.manifest["test_identity_sha256"] == read_json(legacy / "manifest.json")["test_identity_sha256"]


def test_validation_only_never_opens_test_and_honors_yaml(tmp_path):
    path = tmp_path / "custom.yaml"
    path.write_text(yaml.safe_dump({
        "extends": "mac_smoke", "device": "cpu", "workspace": str(ROOT),
        "model": str(tiny_model(tmp_path / "base")), "threads": 1,
        "data": {"test": "missing.csv", "tasks": ["history_to_sid"]},
        "training": {"max_steps": 3}, "sid": {"standard_deviation": 0.03},
        "evaluation": {"top_k": 3, "num_beams": 4, "batch_size": 3},
    }))
    output = tmp_path / "result"
    assert main(["run", "--recipe", "rec_sft_local", "--config", str(path),
                 "--max-steps", "1", "--output-dir", str(output)]) == 0
    manifest = Experiment.verify(output)
    assert "test" not in manifest["recipe"]["data"]["sources"]
    assert set(manifest["datasets"]) == {"train", "validation"}
    assert manifest["actual"]["optimizer_updates"] == 1
    assert manifest["actual"]["sample_exposures_by_task"] == {"history_to_sid": 2}
    assert read_json(output / "training.json")["initialization"]["requested_standard_deviation"] == 0.03
    validation = read_json(output / "metrics.json")["validation"]
    assert "HR@3" in validation["model"] and "HR@10" not in validation["model"]
    assert validation["popularity"]["samples"] == 8
    assert "NDCG@3" in (output / "validation_report.md").read_text()
    assert not (output / "report.md").exists()
    assert all(len(row["predicted_sids"]) == 3 for row in read_jsonl(output / "validation_predictions.jsonl"))
    assert not (output / "test_predictions.jsonl").exists()
    assert not (output / "evaluation_manifest.json").exists()


def test_amazon_cli_matches_legacy_training_decoding_and_compare(tmp_path):
    model = tiny_model(tmp_path / "base")
    settings = recommendation_config("rec_sft_local", device="cpu", workspace=ROOT,
                                     model=model, output_dir=tmp_path / "legacy")
    old = evaluate(settings, train(settings))
    lab = tmp_path / "lab"
    assert main(["run", "--recipe", "rec_sft_local", "--model", str(model), "--device", "cpu",
                 "--workspace", str(ROOT), "--output-dir", str(lab), "--evaluate-test"]) == 0
    manifest = Experiment.verify(lab)
    assert "NDCG@10" in (lab / "report.md").read_text()
    assert manifest["actual"] == read_json(old / "training_manifest.json")["actual"]
    assert read_json(lab / "supervision.json") == read_json(old / "supervision.json")
    assert read_json(lab / "training.json")["initialization"]["sid_embedding_sha256"] == (
        read_json(old / "sid_diagnostics.json")["sid_embedding_sha256"])
    metrics = read_json(lab / "metrics.json")["test"]
    legacy_metrics = read_json(old / "metrics.json")
    assert metrics["model"] == legacy_metrics["model"]
    assert metrics["popularity"] == legacy_metrics["popularity"]
    for a, b in zip(read_jsonl(old / "predictions.jsonl"), read_jsonl(lab / "test_predictions.jsonl"),
                    strict=True):
        assert {key: b[key] for key in a} == a
        assert len(b["predicted_sids"]) == 10 and b["prediction"] == b["predicted_sids"][0]
    comparison = compare([old, lab], settings, tmp_path / "comparison")
    assert read_json(comparison / "comparison.json")["samples"] == 4
    with (lab / "test_predictions.jsonl").open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="checksum"):
        compare([lab], settings, tmp_path / "tampered")


def test_invalid_candidate_budget_fails_before_training(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("extends: mac_smoke\nevaluation: {top_k: 4000, num_beams: 4000}\n")
    with pytest.raises(ValueError, match="catalog"):
        build_recipe("rec_sft_local", config=path, workspace=ROOT)
