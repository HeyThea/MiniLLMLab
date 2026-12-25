"""Publish complete experiments atomically, preserving failed attempts."""

import os
from pathlib import Path

from minionerec.core.artifacts import (
    digest, environment, read_json, source_fingerprint, write_json, write_jsonl,
)
from .core import Component, check_splits
from .sft import SFT


def configuration(value):
    if isinstance(value, Component):
        return {"component": f"{type(value).__module__}.{type(value).__name__}",
                "params": configuration(value.get_params(deep=False))}
    if isinstance(value, dict):
        return {key: configuration(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [configuration(item) for item in value]
    return value


def exact_match(data, predictions):
    rows = data.records
    if data.identities != [(row["sample_id"], row["source_id"]) for row in predictions]:
        raise ValueError("Prediction identities/order do not match evaluation data")
    hits = sum(row["target"].strip() == prediction["prediction"]
               for row, prediction in zip(rows, predictions))
    return {"samples": len(rows), "exact_matches": hits, "exact_match": hits / len(rows),
            "metric_unit": "stripped target string; complete SID for SID targets"}


class Experiment:
    def __init__(self, pipeline, output_dir):
        self.pipeline = pipeline
        self.output_dir = Path(output_dir).expanduser().resolve()

    def run(self, train, *, validation, final_test=None):
        train.require("train")
        validation.require("validation", train.schema)
        if final_test is not None:
            final_test.require("test", train.schema)
        splits = [train, validation] + ([final_test] if final_test is not None else [])
        check_splits(*splits)
        self.pipeline.validate(train.schema)
        # Schema and estimator options fail before loading model weights.
        estimator = self.pipeline.steps[-1][1]
        if not isinstance(estimator, SFT):
            raise ValueError("Experiment checkpoint publication currently supports SFT")
        estimator.validate()
        destination = self.output_dir
        staging = destination.with_name(destination.name + ".incomplete")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            raise FileExistsError(f"Experiment already exists: {destination}")
        staging.mkdir()  # exclusive claim; never overwrite a previous attempt
        manifest = {
            "schema_version": 1, "status": "running",
            "requested": configuration(self.pipeline), "environment": environment(),
            "source": source_fingerprint(Path.cwd()),
            "datasets": {data.role: {"sha256": data.fingerprint, "rows": len(data),
                                    "identities": data.identities} for data in splits},
            "selection": "fixed configuration and last update; no test selection",
            "checkpoint_kind": "inference; resume training is not implemented",
        }
        write_json(staging / "experiment.json", manifest)
        try:
            fitted = self.pipeline.clone().fit(train, validation=validation, directory=staging)
            report = fitted.estimator_.report_
            before = fitted.predict(validation)
            checkpoint = fitted.estimator_.save(staging / "checkpoint")
            # Compare at the saved parameter precision; a separate inference
            # precision change is not a save/load equivalence test.
            reload_dtype = fitted.estimator_.runtime_.parameter_dtype
            del fitted.estimator_.model_
            reloaded = SFT.load(checkpoint, device=fitted.estimator_.device,
                                dtype=reload_dtype, attention=fitted.estimator_.attention)
            after = reloaded.predict(fitted.transform(validation))
            if before != after:
                raise ValueError("Predictions changed after checkpoint reload")
            write_jsonl(staging / "validation_predictions.jsonl", after)
            metrics = {"validation": exact_match(validation, after)}
            if final_test is not None:
                predictions = reloaded.predict(fitted.transform(final_test))
                write_jsonl(staging / "test_predictions.jsonl", predictions)
                metrics["test"] = exact_match(final_test, predictions)
            write_json(staging / "metrics.json", metrics)
            write_json(staging / "training.json", report)
            manifest.update(status="complete", reload_predictions_equal=True,
                            evaluation_runtime=reloaded.runtime_.as_dict(),
                            runtime=report["runtime"], actual=report["actual"],
                            files={str(path.relative_to(staging)): digest(path)
                                   for path in sorted(staging.rglob("*"))
                                   if path.is_file() and path.name != "experiment.json"})
            write_json(staging / "experiment.json", manifest)
            os.rename(staging, destination)
            return destination
        except BaseException as error:
            manifest.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(staging / "experiment.json", manifest)
            raise

    @staticmethod
    def verify(path):
        path = Path(path).resolve()
        manifest = read_json(path / "experiment.json")
        if manifest["status"] != "complete" or path.name.endswith(".incomplete"):
            raise ValueError("Experiment is not complete")
        for name, checksum in manifest["files"].items():
            artifact = (path / name).resolve()
            if not artifact.is_relative_to(path) or digest(artifact) != checksum:
                raise ValueError(f"Experiment artifact changed: {name}")
        return manifest
