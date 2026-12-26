"""Translate staged recommendation training to the shared SFT estimator."""

from ..artifacts import (digest, model_fingerprint, read_jsonl, resolve_path, start_run, write_json)
from ..context import RunContext
from ..core import DatasetView
from ..device import hardware_info
from ..training.engine import weighted_token_loss as weighted_token_loss
from .catalog import Catalog
from .config import validate_config
from .modeling import recommendation_datasets as recommendation_datasets
from .prepare import prepare_data
from .recipe import recommendation_pipeline


def train(config):
    validate_config(config)
    context = RunContext.for_training(
        resolve_path(config, config["output_dir"]), device=config["device"], dtype=config["dtype"],
        attention=config["attention"], seed=config["seed"], data_seed=config["data_seed"],
        threads=config["threads"])
    prepared = prepare_data(config)
    directory, manifest = start_run(config, "train")
    manifest["runtime"] = context.runtime.as_dict()
    checkpoint = directory / "final_checkpoint"
    if checkpoint.exists():
        raise FileExistsError(f"Training checkpoint exists; choose a new output: {checkpoint}")
    write_json(directory / "training_manifest.json", manifest)
    try:
        catalog = Catalog.load(prepared / "index.json")
        pipeline = recommendation_pipeline(config, catalog, ranked=False)
        task, estimator = (component for _, component in pipeline.steps)

        def view(filename, role):
            rows = read_jsonl(prepared / filename)
            for row in rows:
                if row["task"] in ("sid_to_title", "title_to_sid"):
                    sid = row["input"] if row["task"] == "sid_to_title" else row["target"]
                    row["source_id"] = f"catalog:{sid}"
                else:
                    # Expanded training labels use task:train:row. Validation uses valid:row.
                    row["source_id"] = row["sample_id"].removeprefix(row["task"] + ":")
            return task.transform(DatasetView(rows, role=role, schema="recommendation"))

        estimator.fit_with_context(view("training.jsonl", "train"),
                                   validation=view("validation.jsonl", "validation"), context=context)
        report = estimator.report_
        write_json(directory / "sid_diagnostics.json",
                   {**catalog.diagnostics(), **report["initialization"]})
        estimator.save(checkpoint)
        manifest.update(status="complete", hardware=hardware_info(runtime=context.runtime),
                        model_source=report["model_source"], checkpoint=model_fingerprint(checkpoint),
                        prepared_manifest_sha256=digest(prepared / "manifest.json"),
                        model_seed=config["seed"], data_seed=config["data_seed"],
                        actual=report["actual"], validation=report["validation"],
                        adaptation=report["adaptation"], parameters=report["parameters"],
                        generation=report["generation"],
                        timing=report["timing"], memory=report["memory"],
                        checkpoint_selection="last update; no test selection")
        write_json(directory / "training_manifest.json", manifest)
        return checkpoint
    except Exception as error:
        manifest.update(status="failed", error=str(error))
        write_json(directory / "training_manifest.json", manifest)
        raise
