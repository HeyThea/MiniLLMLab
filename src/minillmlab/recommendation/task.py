"""Map recommendation examples to the supervised schema."""

from ..core import DatasetView, Transformer
from .prompts import TASK_NAMES, task_prompt


class RecommendationTask(Transformer):
    input_schema = "recommendation"
    output_schema = "prompt_completion"

    def __init__(self, split_prompt=False):
        self.split_prompt = split_prompt

    def transform(self, data):
        data.require(schema=self.input_schema)
        rows = []
        for row in data.records:
            if row.get("task") not in TASK_NAMES:
                raise ValueError("Unknown recommendation task")
            if data.role != "predict" and not isinstance(row.get("target"), str):
                raise ValueError("Labeled recommendation data requires string target")
            parts = task_prompt(row)
            rows.append({**row, "prompt": parts if self.split_prompt else "".join(parts)})
        return DatasetView(rows, role=data.role, schema=self.output_schema)
