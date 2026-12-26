"""Adapters for the existing Amazon interaction, SID and ranking protocols."""

from dataclasses import dataclass
from pathlib import Path

from minillmlab.artifacts import (
    digest,
    object_digest,
    read_json,
    write_json,
    write_jsonl,
)
from minillmlab.recommendation.config import validate_config
from minillmlab.device import hardware_info, memory_stats
from minillmlab.recommendation.prepare import build_rows, sample_identity
from minillmlab.recommendation.metrics import ranking_cutoffs, ranking_metrics
from minillmlab.recommendation.evaluation import (
    decode_histories,
    evaluation_protocol,
    popularity_records,
    ranked_record,
    write_report,
)
from minillmlab.recommendation.catalog import Catalog

from ..evaluation import EvaluationProtocol, exact_match
from ..core import Component, DatasetBuilder, DatasetView, check_splits
from ..inference import generation_metadata


@dataclass
class RecommendationData:
    train: DatasetView
    validation: DatasetView
    test: DatasetView | None
    catalog: Catalog
    manifest: dict


class RecommendationBuilder(DatasetBuilder):
    """Expand training interactions only after the original split has been selected."""

    def build(self, config, *, include_test=False):
        validate_config(config)
        rows = build_rows(config, include_test=include_test)
        sources = rows.manifest["sources"]

        def source_id(split, position):
            return f"{sources[split]['sha256']}:{position}"

        def evaluation_view(records, split, role):
            return DatasetView([{
                "sample_id": row["sample_id"], "source_id": source_id(split, row["source_row"]),
                "user_id": row["user_id"], "task": "history_to_sid", "history": row["history"],
                "target": row["item_sid"],
            } for row in records], role=role, schema="recommendation")

        training = []
        for row in rows.training:
            if row["sample_id"] in rows.interaction_sources:
                # Both labels from one interaction must retain the same source identity.
                source = source_id("train", rows.interaction_sources[row["sample_id"]])
            else:
                sid = row["input"] if row["task"] == "sid_to_title" else row["target"]
                source = f"catalog:{sid}"
            training.append({**row, "source_id": source})
        train = DatasetView(training, role="train", schema="recommendation")
        validation = evaluation_view(rows.validation, "valid", "validation")
        test = evaluation_view(rows.testing, "test", "test") if include_test else None
        check_splits(*(view for view in (train, validation, test) if view is not None))
        return RecommendationData(train, validation, test, rows.catalog, rows.manifest)


class CatalogDecoder(Component):
    """Beam search with the same prompt and candidate rules as MiniOneRec evaluate."""

    def __init__(self, top_k=10, num_beams=10, batch_size=4, prompt_style="shared",
                 history_mode="original"):
        self.top_k = top_k
        self.num_beams = num_beams
        self.batch_size = batch_size
        self.prompt_style = prompt_style
        self.history_mode = history_mode

    def validate(self, catalog):
        if any(type(value) is not int or value < 1
               for value in (self.top_k, self.num_beams, self.batch_size)):
            raise ValueError("top_k, num_beams and batch_size must be positive integers")
        if self.top_k > min(len(catalog.sids), self.num_beams):
            raise ValueError("top_k exceeds the catalog or beam budget")
        if self.prompt_style not in ("shared", "legacy_eval"):
            raise ValueError("Unknown prompt style")
        if self.history_mode not in ("original", "removed", "permuted"):
            raise ValueError("Unknown history mode")

    def predict(self, estimator, rows):
        if any(row["task"] != "history_to_sid" for row in rows):
            raise ValueError("CatalogDecoder expects history_to_sid rows")
        catalog = Catalog(estimator.catalog)
        candidates, self.timing_ = decode_histories(
            estimator.model_, estimator.tokenizer_, rows, catalog, estimator.runtime_.torch_device,
            self.get_params(), estimator.cutoff_len, estimator.data_seed,
            generation=estimator.generation)
        return [ranked_record({"sample_id": row["sample_id"], "source_id": row["source_id"],
                               "prediction": sids[0]}, sids, catalog)
                for row, sids in zip(rows, candidates, strict=True)]


class RecommendationEvaluator(EvaluationProtocol):
    """Score full SIDs and publish test evidence readable by the original compare command."""

    def __init__(self, manifest, *, checkpoint=None):
        self.manifest = manifest
        self.checkpoint = checkpoint

    def evaluate(self, data, predictions, directory, estimator):
        catalog = Catalog(estimator.catalog)
        decoder = estimator.decoder
        sources = self.manifest["sources"]
        if catalog.fingerprint != self.manifest["catalog"]["catalog_sha256"]:
            raise ValueError("Evaluation catalog differs from the selected dataset")
        train = Path(sources["train"]["path"])
        if digest(train) != sources["train"]["sha256"]:
            raise ValueError("Training source changed before popularity evaluation")
        rows = [{**row, "item_sid": row["target"]} for row in data.records]
        identities = sample_identity(rows)
        records = [{**prediction, **identity}
                   for prediction, identity in zip(predictions, identities, strict=True)]
        baseline = popularity_records(train, rows, decoder.top_k)
        cutoffs = ranking_cutoffs(decoder.top_k)
        metrics = {
            "model": ranking_metrics(records, cutoffs, len(catalog.sids)),
            "popularity": ranking_metrics(baseline, cutoffs, len(catalog.sids)),
            "catalog": catalog.diagnostics(),
        }
        predicted = directory / f"{data.role}_predictions.jsonl"
        popular = directory / f"{data.role}_popularity_predictions.jsonl"
        write_jsonl(predicted, records)
        write_jsonl(popular, baseline)
        evidence = {
            "status": "complete", "stage": "evaluate", "split": data.role,
            "sources": sources, "catalog_sha256": catalog.fingerprint,
            "protocol": evaluation_protocol(decoder.get_params(), estimator.cutoff_len),
            "generation": generation_metadata(estimator.model_, estimator.generation),
            "prediction_sha256": digest(predicted), "popularity_prediction_sha256": digest(popular),
            "runtime": estimator.runtime_.as_dict(), "timing": decoder.timing_,
            "hardware": hardware_info(runtime=estimator.runtime_),
            "memory": memory_stats(estimator.runtime_.torch_device),
            "checkpoint": read_json((self.checkpoint or directory / "checkpoint") / "estimator.json")["files"],
        }
        if data.role == "test":
            evidence["test_identity_sha256"] = object_digest(identities)
            write_json(directory / "evaluation_manifest.json", evidence)
        else:
            evidence["validation_identity_sha256"] = object_digest(identities)
            write_json(directory / "validation_manifest.json", evidence)
        write_report(directory, metrics, evidence)
        return {**exact_match(data, predictions), **metrics}
