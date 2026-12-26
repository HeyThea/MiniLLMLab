"""Dependency direction, extensibility and run isolation."""

import subprocess
import sys

import pytest

from minillmlab import (ComponentRegistry, DatasetView, Estimator, EvaluationProtocol,
                        Experiment, ExperimentGroup, Pipeline, TextTask)
from minillmlab.artifacts import read_json, write_json


def test_framework_imports_without_compatibility_namespaces():
    script = """
import sys
sys.modules['minionerec'] = None
sys.modules['minimaconerec'] = None
from minillmlab.cli import build_parser
from minillmlab.recipes import build_recipe
from minillmlab.recommendation.config import load_config
assert load_config("mac_baseline")["training"]["max_steps"] == 375
assert build_recipe("text_sft_tiny", model="offline").validate("text")
build_parser()
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_legacy_imports_are_aliases_including_packaged_resources():
    from importlib.resources import files
    from minillmlab import artifacts, device
    from minillmlab.recommendation import training
    from minionerec.core import artifacts as legacy_artifacts, device as legacy_device
    from minionerec.training import sft as legacy_training
    assert legacy_artifacts is artifacts and legacy_device is device
    assert legacy_training is training
    assert (files("minionerec.configs") / "mac_smoke.yaml").read_bytes() == (
        files("minillmlab.recommendation.configs") / "mac_smoke.yaml").read_bytes()


def test_registry_resolves_only_declared_components():
    registry = ComponentRegistry()
    registry.register("task", TextTask)
    assert registry.create("task", instruction="custom").instruction == "custom"
    with pytest.raises(ValueError, match="duplicate"):
        registry.register("task", TextTask)
    with pytest.raises(TypeError, match="Component"):
        registry.register("invalid", object)
    with pytest.raises(ValueError, match="Unknown"):
        registry.create("os.system")


class Constant(Estimator):
    input_schema = "numeric"

    def fit(self, train, *, validation, directory):
        self.value_ = train.records[0]["value"]
        return self

    def predict(self, data):
        return [{"sample_id": sample, "source_id": source, "value": self.value_}
                for sample, source in data.identities]

    def save(self, path):
        write_json(path / "value.json", self.value_)
        return path

    @classmethod
    def load(cls, path):
        estimator = cls()
        estimator.value_ = read_json(path / "value.json")
        return estimator


class AbsoluteError(EvaluationProtocol):
    def evaluate(self, data, predictions, directory, estimator):
        return {"error": abs(data.records[0]["value"] - predictions[0]["value"])}


def numeric(role, value):
    return DatasetView([{"sample_id": role, "source_id": role, "value": value}],
                       role=role, schema="numeric")


def test_experiment_publishes_non_language_estimator_and_custom_metric(tmp_path):
    run = Experiment(Pipeline([("constant", Constant())]), tmp_path / "run", evaluator=AbsoluteError())
    path = run.run(numeric("train", 2), validation=numeric("validation", 7),
                   final_test=numeric("test", 1))
    assert Experiment.verify(path)["reload_predictions_equal"]
    assert read_json(path / "metrics.json") == {"validation": {"error": 5}, "test": {"error": 1}}


def test_changed_reload_cannot_be_published(tmp_path):
    class Broken(Constant):
        @classmethod
        def load(cls, path):
            estimator = super().load(path)
            estimator.value_ += 1
            return estimator

    run = Experiment(Pipeline([("constant", Broken())]), tmp_path / "broken", evaluator=AbsoluteError())
    with pytest.raises(ValueError, match="changed after checkpoint"):
        run.run(numeric("train", 2), validation=numeric("validation", 7))
    assert not run.output_dir.exists()
    assert read_json(tmp_path / "broken.incomplete" / "experiment.json")["status"] == "failed"


def test_group_plan_and_process_isolation(tmp_path):
    class Job:
        directory = tmp_path / "trial"

        def command(self, stage):
            return [sys.executable, "-c", "print('ran')"]

    job = Job()
    with pytest.raises(ValueError, match="unique"):
        ExperimentGroup(tmp_path, [job, job])
    group = ExperimentGroup(tmp_path, [job])
    group.freeze_plan({"seeds": [42]})
    with pytest.raises(ValueError, match="plan changed"):
        group.freeze_plan({"seeds": [43]})
    group.run_stage("train")
    group.run_stage("train", verified=lambda candidate: candidate is job)
    assert [log.read_text().strip() for log in job.directory.glob("train-*.log")] == ["ran"]
