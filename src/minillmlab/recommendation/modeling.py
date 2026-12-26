"""Catalog vocabulary extension, task supervision and constrained generation."""

from collections import Counter
import math

from ..artifacts import object_digest, write_json
from ..core import Component
from .adapters import CatalogDecoder
from .catalog import Catalog
from .evaluation import generate_batch
from .initialization import extend_sid


class SIDAdapter(Component):
    def __init__(self, mapping, layout, standard_deviation):
        self.mapping = mapping
        self.layout = layout
        self.standard_deviation = standard_deviation

    def validate(self, decoder):
        if self.layout not in ("all_new", "reuse") or not (
                math.isfinite(self.standard_deviation) and self.standard_deviation > 0):
            raise ValueError("Invalid SID layout or standard deviation")
        if self.mapping is None or (decoder is not None and not isinstance(decoder, CatalogDecoder)):
            raise ValueError("Ranked prediction requires a CatalogDecoder and a catalog")
        catalog = Catalog(self.mapping)
        if decoder is not None:
            decoder.validate(catalog)

    def initialize(self, model, tokenizer):
        return extend_sid(model, tokenizer, Catalog(self.mapping), self.layout, self.standard_deviation)

    def generate(self, estimator, task, tokens):
        if task in ("history_to_sid", "title_to_sid"):
            return generate_batch(estimator.model_, estimator.tokenizer_, [tokens],
                                  Catalog(self.mapping), estimator.runtime_.torch_device,
                                  top_k=1, num_beams=1, generation=estimator.generation)[0][0]
        return None

    def datasets(self, encoded, validation, initialization, context):
        return recommendation_datasets(encoded, validation, initialization,
                                       context.data_seed, context.directory)


def recommendation_datasets(encoded, validation, initialization, data_seed, directory):
    """Match the original train order and double validation shuffle for both entry points."""
    from datasets import Dataset

    training = Dataset.from_list(encoded).shuffle(seed=data_seed)
    valid = Dataset.from_list(validation).shuffle(seed=data_seed).shuffle(seed=data_seed)
    sid_ids = set(initialization["sid_token_ids"].values())
    supervised = Counter(value for row in encoded for value in row["labels"] if value in sid_ids)
    write_json(directory / "supervision.json", {
        "positive_sid_tokens": len(supervised), "catalog_sid_tokens": len(sid_ids),
        "positive_sid_positions": sum(supervised.values()),
        "per_token_positive_counts": {token: supervised[value]
                                     for token, value in initialization["sid_token_ids"].items()},
        "training_sequence_sha256": object_digest([
            [row["input_ids"], row["labels"]] for row in training]),
        "validation_sequence_sha256": object_digest([
            [row["input_ids"], row["labels"]] for row in valid]),
        "task_rows": dict(Counter(row["task"] for row in encoded))})
    return training, valid, sid_ids
