"""Task-independent fitting, checkpoint validation and publication."""

from inspect import getattr_static

from .artifacts import ArtifactStore, write_json
from .core import Component, Estimator, check_splits
from .evaluation import EvaluationProtocol, evaluate_predictions


def configuration(value):
    if isinstance(value, Component):
        return {"component": f"{type(value).__module__}.{type(value).__name__}",
                "params": configuration(value.get_params(deep=False))}
    if isinstance(value, dict):
        return {key: configuration(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [configuration(item) for item in value]
    return value


class Experiment:
    def __init__(self, pipeline, output_dir, *, evaluator=None):
        self.pipeline = pipeline
        self.store = ArtifactStore(output_dir)
        self.output_dir = self.store.destination
        self.evaluator = evaluator if evaluator is not None else EvaluationProtocol()

    def run(self, train, *, validation, final_test=None, recipe=None):
        train.require("train")
        validation.require("validation", train.schema)
        if final_test is not None:
            final_test.require("test", train.schema)
        splits = [train, validation] + ([final_test] if final_test is not None else [])
        check_splits(*splits)
        self.pipeline.validate(train.schema)
        estimator = self.pipeline.steps[-1][1]
        if any(getattr_static(type(estimator), method) is getattr_static(Estimator, method)
               for method in ("save", "load")):
            raise ValueError("Experiment requires an estimator with save and load")
        estimator.validate()
        manifest = {
            "requested": configuration(self.pipeline),
            "datasets": {data.role: {"sha256": data.fingerprint, "rows": len(data),
                                    "identities": data.identities} for data in splits},
            "selection": "fixed configuration and last update; no test selection",
            "checkpoint_kind": "inference; resume training is not implemented",
        }
        if recipe is not None:
            manifest["recipe"] = recipe
        with self.store.publish(manifest) as staging:
            fitted = self.pipeline.clone().fit(train, validation=validation, directory=staging)
            trained = fitted.estimator_
            report = getattr(trained, "report_", {})
            features = fitted.transform(validation)
            before = trained.predict(features)
            checkpoint = trained.save(staging / "checkpoint")
            reload_options = trained.load_options()
            evaluation_options = trained.load_options(evaluation=True)
            trained.release()
            restored = type(trained).load(checkpoint, **reload_options)
            after = restored.predict(features)
            if before != after:
                raise ValueError("Predictions changed after checkpoint reload")
            if evaluation_options != reload_options:
                restored.release()
                restored = type(trained).load(checkpoint, **evaluation_options)
                after = restored.predict(features)
            metrics = {"validation": evaluate_predictions(
                self.evaluator, validation, after, staging, restored)}
            if final_test is not None:
                predictions = restored.predict(fitted.transform(final_test))
                metrics["test"] = evaluate_predictions(
                    self.evaluator, final_test, predictions, staging, restored)
            write_json(staging / "metrics.json", metrics)
            write_json(staging / "training.json", report)
            manifest.update(reload_predictions_equal=True,
                            evaluation_runtime=restored.runtime_metadata(),
                            runtime=report.get("runtime", {}), actual=report.get("actual", {}))
        return self.output_dir

    verify = staticmethod(ArtifactStore.verify)
