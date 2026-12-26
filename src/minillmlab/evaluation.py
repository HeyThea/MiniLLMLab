"""Shared evaluation identity contract and default string scoring."""

from .artifacts import write_jsonl


def evaluate_predictions(protocol, data, predictions, directory, estimator):
    if data.identities != [(row["sample_id"], row["source_id"]) for row in predictions]:
        raise ValueError("Prediction identities/order do not match evaluation data")
    return protocol.evaluate(data, predictions, directory, estimator)


def exact_match(data, predictions):
    rows = data.records
    hits = sum(row["target"].strip() == prediction["prediction"]
               for row, prediction in zip(rows, predictions, strict=True))
    return {"samples": len(rows), "exact_matches": hits, "exact_match": hits / len(rows),
            "metric_unit": "stripped target string; complete SID for SID targets"}


class EvaluationProtocol:
    """Override evaluate for task-specific metrics. Identity checks always run first."""

    def evaluate(self, data, predictions, directory, estimator):
        write_jsonl(directory / f"{data.role}_predictions.jsonl", predictions)
        return exact_match(data, predictions)
