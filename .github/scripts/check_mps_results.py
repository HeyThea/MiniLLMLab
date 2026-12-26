"""Verify that the smoke pipeline trained and decoded on a real MPS backend."""

import argparse
import json
import math
from pathlib import Path

from minillmlab.artifacts import digest, read_json, write_json
from minillmlab.recommendation.config import load_config
from minillmlab.recommendation.metrics import ranking_metrics
from minillmlab.recommendation.evaluation import load_verified_predictions


def verify(directory):
    directory = Path(directory).resolve()
    config = load_config(directory / "train_config.yaml")
    if config["device"] != "mps" or config["dtype"] != "float32":
        raise ValueError("Smoke training must explicitly use MPS and float32")

    training = read_json(directory / "training_manifest.json")
    evaluation = read_json(directory / "evaluation_manifest.json")
    for stage, manifest in (("training", training), ("evaluation", evaluation)):
        hardware = manifest.get("hardware", {})
        if manifest.get("status") != "complete":
            raise ValueError(f"{stage} did not complete")
        if (hardware.get("device") != "mps"
                or hardware.get("architecture") != "arm64"
                or not hardware.get("mps_available")
                or not hardware.get("os", "").startswith("macOS-")):
            raise ValueError(f"{stage} did not run on Apple Silicon MPS")

    actual = training["actual"]
    expected_updates = config["training"]["max_steps"]
    expected_exposures = (expected_updates * config["training"]["micro_batch_size"]
                          * config["training"]["gradient_accumulation_steps"])
    if actual["optimizer_updates"] != expected_updates or expected_updates != 2:
        raise ValueError("Smoke training must perform exactly two optimizer updates")
    if actual["sample_exposures"] != expected_exposures:
        raise ValueError("Training sample exposures differ from the requested budget")
    if actual["actual_sid_positive_positions"] <= 0:
        raise ValueError("Training did not expose any supervised SID positions")
    loss = training["validation"]["eval_loss"]
    if not math.isfinite(loss):
        raise ValueError("Validation loss is not finite")

    checkpoint = directory / "final_checkpoint"
    files = training["checkpoint"]["files"]
    if not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Training did not save model weights")
    if not (checkpoint / "tokenizer.json").is_file():
        raise ValueError("Training did not save the tokenizer")
    for name, checksum in files.items():
        if digest(checkpoint / name) != checksum:
            raise ValueError(f"Training checkpoint changed: {name}")
    if evaluation["checkpoint"]["files"] != files:
        raise ValueError("Evaluation did not use the saved training checkpoint")

    records, manifest, catalog, _ = load_verified_predictions(directory, config)
    if len(records) != config["data"]["test_samples"] or len(records) != 4:
        raise ValueError("Smoke decoding must contain exactly four verified samples")
    metrics = ranking_metrics(records, catalog_size=len(catalog.sids))
    # JSON stores integer rank-count keys as strings.
    serialized_metrics = json.loads(json.dumps(metrics, allow_nan=False))
    if serialized_metrics != read_json(directory / "metrics.json")["model"]:
        raise ValueError("Saved metrics do not match verified predictions")

    result = {
        "status": "complete",
        "device": "mps",
        "python": training["hardware"]["python"],
        "optimizer_updates": actual["optimizer_updates"],
        "sample_exposures": actual["sample_exposures"],
        "validation_loss": loss,
        "prediction_samples": len(records),
        "candidates_per_sample": manifest["protocol"]["top_k"],
        "prediction_sha256": digest(directory / "predictions.jsonl"),
    }
    write_json(directory / "mps_acceptance.json", result)
    print(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    verify(parser.parse_args().directory)
