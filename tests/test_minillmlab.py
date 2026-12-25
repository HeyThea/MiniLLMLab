"""Framework contracts, real shared-engine tasks and publication boundaries."""

import subprocess
import sys

import pytest

from minillmlab import DatasetView, Experiment, Pipeline, SFT, TextTask
from minillmlab.core import Estimator, Transformer, check_splits
from minillmlab.recipes import build_recipe, recipe_data, tiny_model
from minionerec.core.artifacts import read_json


class LearnedPrefix(Transformer):
    input_schema = "text"
    output_schema = "text"

    def __init__(self, prefix=""):
        self.prefix = prefix

    def fit(self, data):
        super().fit(data)
        self.seen_ = data.identities
        self.prefix_ = self.prefix + data.records[0]["input"]
        return self

    def transform(self, data):
        return DatasetView([{**row, "input": self.prefix_ + row["input"]}
                            for row in data.records], role=data.role, schema="text")


class Recorder(Estimator):
    input_schema = "text"

    def fit(self, train, *, validation, directory):
        self.train_, self.validation_ = train, validation
        return self

    def predict(self, data):
        return data.records


def test_clone_copies_only_configuration_and_nested_params():
    step = LearnedPrefix("a")
    train, validation, _ = recipe_data("text_sft_tiny")
    step.fit(train)
    cloned = step.clone()
    assert cloned.get_params() == {"prefix": "a"}
    assert not hasattr(cloned, "prefix_")
    pipeline = Pipeline([("prefix", step), ("model", Recorder())])
    cloned_pipeline = pipeline.clone()
    assert not hasattr(cloned_pipeline.steps[0][1], "seen_")
    cloned_pipeline.set_params(prefix__prefix="b")
    assert pipeline.get_params()["prefix__prefix"] == "a"
    assert cloned_pipeline.get_params()["prefix__prefix"] == "b"
    with pytest.raises(ValueError, match="Unknown"):
        cloned_pipeline.set_params(prefix__unknown=1)
    estimator = SFT("unused", training={"task_weights": {"text": 2}})
    second = estimator.clone()
    second.training["task_weights"]["text"] = 3
    assert estimator.training["task_weights"]["text"] == 2


def test_validation_routes_through_training_fitted_transformer(tmp_path):
    train, validation, test = recipe_data("text_sft_tiny")
    prefix = LearnedPrefix("fixed:")
    pipeline = Pipeline([("prefix", prefix), ("model", Recorder())])
    pipeline.fit(train, validation=validation, directory=tmp_path)
    fitted = pipeline.steps_[0][1]
    assert fitted.seen_ == train.identities
    assert not hasattr(prefix, "seen_")
    assert pipeline.estimator_.validation_.records[0]["input"].startswith(fitted.prefix_)
    pipeline.predict(test)
    assert fitted.seen_ == train.identities
    copied = train.records
    copied[0]["input"] = "mutated"
    assert train.records[0]["input"] != "mutated"
    pipeline.set_params(prefix__prefix="new")
    with pytest.raises(ValueError, match="not fitted"):
        pipeline.predict(test)


def test_roles_overlap_and_illegal_combinations_fail_before_fit(tmp_path):
    train, validation, test = recipe_data("text_sft_tiny")
    with pytest.raises(ValueError, match="Expected validation"):
        Pipeline([("task", TextTask()), ("model", SFT("missing"))]).fit(
            train, validation=test, directory=tmp_path)
    leaked = DatasetView([{**validation.records[0], "source_id": train.records[0]["source_id"]}],
                         role="validation", schema="text")
    with pytest.raises(ValueError, match="overlap"):
        check_splits(train, leaked)
    with pytest.raises(ValueError, match="expects"):
        Pipeline([("model", SFT("missing"))]).validate("text")
    assert not list(tmp_path.iterdir())


def test_transformers_cannot_expand_rows(tmp_path):
    class Expander(LearnedPrefix):
        def transform(self, data):
            rows = data.records
            rows.append({**rows[0], "sample_id": "extra"})
            return DatasetView(rows, role=data.role, schema="text")
    train, validation, _ = recipe_data("text_sft_tiny")
    with pytest.raises(ValueError, match="DatasetBuilder"):
        Pipeline([("bad", Expander()), ("model", Recorder())]).fit(
            train, validation=validation, directory=tmp_path)


def test_api_and_command_help_do_not_import_torch():
    code = (
        "import sys; import minillmlab; from minillmlab.cli import build_parser; "
        "build_parser(); assert 'torch' not in sys.modules; "
        "assert 'transformers' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    for name in ("minillmlab", "minimaconerec", "minionerec"):
        result = subprocess.run([sys.executable, "-m", name, "--help"],
                                check=True, capture_output=True, text=True)
        assert "doctor" in result.stdout


@pytest.fixture
def base_model(tmp_path):
    return tiny_model(tmp_path / "base")


@pytest.mark.parametrize("name", ["text_sft_tiny", "rec_sft_tiny"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("mps", marks=pytest.mark.mps),
    pytest.param("cuda:0", marks=pytest.mark.cuda),
])
def test_both_real_tasks_train_reload_predict_and_publish(name, device, base_model, tmp_path):
    import torch
    from minionerec.sid.initialization import tensor_digest
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("Real MPS hardware required")
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("Real CUDA hardware required")
    pipeline = build_recipe(name, device=device, model=base_model, max_steps=1)
    train, validation, test = recipe_data(name)
    destination = Experiment(pipeline, tmp_path / "run").run(
        train, validation=validation, final_test=test)
    manifest = Experiment.verify(destination)
    assert manifest["status"] == "complete"
    assert manifest["actual"]["optimizer_updates"] == 1
    assert manifest["actual"]["sample_exposures"] == 2
    assert manifest["reload_predictions_equal"]
    assert manifest["runtime"]["resolved"]["device"] == device
    assert not hasattr(pipeline, "steps_")
    metrics = read_json(destination / "metrics.json")
    assert metrics["validation"]["samples"] == metrics["test"]["samples"] == 2
    report = read_json(destination / "training.json")
    reloaded = SFT.load(destination / "checkpoint", device="cpu")
    if name == "rec_sft_tiny":
        ids = sorted(report["initialization"]["sid_token_ids"].values())
        after = tensor_digest(reloaded.model_.get_input_embeddings().weight[ids].float())
        assert after != report["initialization"]["sid_embedding_sha256"]
        predictions = reloaded.predict(pipeline.steps[0][1].transform(test))
        assert all(row["prediction"] in {"<item_0>", "<item_1>", "<item_2>"} for row in predictions)
    else:
        from transformers import AutoModelForCausalLM
        original = AutoModelForCausalLM.from_pretrained(base_model)
        assert tensor_digest(reloaded.model_.get_input_embeddings().weight) != tensor_digest(
            original.get_input_embeddings().weight)
    with pytest.raises(FileExistsError):
        Experiment(pipeline, destination).run(train, validation=validation)
    (destination / "metrics.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        Experiment.verify(destination)


def test_failure_is_preserved_and_cannot_be_published(base_model, tmp_path, monkeypatch):
    train, validation, _ = recipe_data("text_sft_tiny")
    pipeline = build_recipe("text_sft_tiny", model=base_model, device="cpu", max_steps=1)

    def fail(*args, **kwargs):
        raise RuntimeError("injected training failure")

    monkeypatch.setattr(SFT, "fit", fail)
    with pytest.raises(RuntimeError, match="injected"):
        Experiment(pipeline, tmp_path / "failed").run(train, validation=validation)
    assert not (tmp_path / "failed").exists()
    incomplete = tmp_path / "failed.incomplete"
    assert read_json(incomplete / "experiment.json")["status"] == "failed"
    with pytest.raises(ValueError, match="not complete"):
        Experiment.verify(incomplete)


def test_encoding_masks_prompt_and_preserves_target(base_model):
    from transformers import AutoTokenizer
    from minionerec.data.tasks import encode_text
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    estimator = SFT(str(base_model), cutoff_len=32)
    data = DatasetView([{"sample_id": "a", "source_id": "a", "prompt": "long prompt " * 100,
                         "target": "yes", "task": "text"}], role="train", schema="prompt_completion")
    row = estimator._encode(data, tokenizer)[0]
    target = encode_text(tokenizer, "yes\n", eos=True)
    assert len(row["input_ids"]) == 32
    assert row["labels"] == [-100] * (32 - len(target)) + target


def test_cli_offline_recipe_default_uses_validation_only(tmp_path):
    result = subprocess.run([
        sys.executable, "-m", "minillmlab", "run", "--recipe", "text_sft_tiny",
        "--device", "cpu", "--max-steps", "1", "--output-dir", str(tmp_path / "cli"),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "test" not in Experiment.verify(tmp_path / "cli")["datasets"]
    assert not (tmp_path / "cli" / "test_predictions.jsonl").exists()
