"""Task adapters turn raw inputs into a shared prompt/completion schema."""

from .recommendation.task import RecommendationTask as RecommendationTask
from .core import DatasetView, Transformer


class TextTask(Transformer):
    input_schema = "text"
    output_schema = "prompt_completion"

    def __init__(self, instruction="Complete the response."):
        self.instruction = instruction

    def transform(self, data):
        data.require(schema=self.input_schema)
        rows = []
        for row in data.records:
            if not isinstance(row.get("input"), str):
                raise ValueError("TextTask requires string input")
            if data.role != "predict" and not isinstance(row.get("target"), str):
                raise ValueError("Labeled text data requires string target")
            rows.append({**row, "prompt": f"{self.instruction}\nInput: {row['input']}\nResponse: ",
                         "task": "text_sft"})
        return DatasetView(rows, role=data.role, schema=self.output_schema)
