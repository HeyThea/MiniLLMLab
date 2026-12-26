"""Build a recommendation pipeline or evaluate its sealed inference checkpoint."""

from pathlib import Path

from ..artifacts import ArtifactStore, digest, write_json
from ..device import seed_everything
from ..evaluation import evaluate_predictions
from ..pipeline import Pipeline
from ..registry import components
from .adapters import RecommendationEvaluator


def recommendation_pipeline(settings, catalog, *, ranked=True):
    estimator = components.create(
        "sft",
        model=settings["model"], device=settings["device"], dtype=settings["dtype"],
        adaptation=settings.get("adaptation"), generation=settings.get("generation"),
        attention=settings["attention"], training=settings["training"],
        cutoff_len=settings["data"]["cutoff_len"], seed=settings["seed"],
        data_seed=settings["data_seed"], threads=settings["threads"],
        catalog=catalog.mapping, local_files_only=settings["local_files_only"],
        sid_layout=settings["sid"]["layout"],
        sid_standard_deviation=settings["sid"]["standard_deviation"],
        decoder=components.create("catalog_decoder", **settings["evaluation"]) if ranked else None,
    )
    estimator.validate()
    return Pipeline([("task", components.create("recommendation", split_prompt=True)), ("model", estimator)])


def evaluate_test(experiment, output_dir):
    """Publish a separate, linked test run without mutating or retraining the parent."""
    parent = Path(experiment).expanduser().resolve()
    saved = ArtifactStore.verify(parent)
    recipe = saved.get("recipe", {})
    if recipe.get("name") not in ("rec_sft_baseline", "rec_sft_local"):
        raise ValueError("evaluate-test requires a real-data recommendation experiment")
    store = ArtifactStore(output_dir)
    if store.destination.is_relative_to(parent):
        raise ValueError("Test output must be outside the training experiment")
    settings = recipe["config"]
    data = components.create("recommendation_builder").build(settings, include_test=True)
    for split in (data.train, data.validation):
        if split.fingerprint != saved["datasets"][split.role]["sha256"]:
            raise ValueError(f"Training input changed: {split.role}")
    for key, source in recipe["data"]["sources"].items():
        if data.manifest["sources"][key] != source:
            raise ValueError(f"Experiment source changed: {key}")
    if "test" in saved["datasets"] and data.test.fingerprint != saved["datasets"]["test"]["sha256"]:
        raise ValueError("Test selection changed")
    checkpoint = parent / "checkpoint"
    runtime = saved["runtime"]["resolved"]
    manifest = {"stage": "evaluate-test", "parent_sha256": digest(parent / "experiment.json"),
                "datasets": {"test": {"sha256": data.test.fingerprint, "rows": len(data.test),
                                       "identities": data.test.identities}}}
    with store.publish(manifest) as directory:
        seed_everything(settings["seed"], settings["threads"])
        pipeline = recommendation_pipeline(settings, data.catalog)
        task, model = (step for _, step in pipeline.steps)
        estimator = type(model).load(checkpoint, device=runtime["device"], dtype=runtime["dtype"],
                                     attention=runtime["attention"])
        predictions = estimator.predict(task.transform(data.test))
        evaluator = RecommendationEvaluator(data.manifest, checkpoint=checkpoint)
        metrics = evaluate_predictions(evaluator, data.test, predictions, directory, estimator)
        write_json(directory / "metrics.json", {"test": metrics})
        manifest["evaluation_runtime"] = estimator.runtime_metadata()
    return store.destination
