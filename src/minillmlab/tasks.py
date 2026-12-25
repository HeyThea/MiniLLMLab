"""Task adapters turn raw inputs into a shared prompt/completion schema."""

from minionerec.data.tasks import task_prompt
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


class RecommendationTask(Transformer):
    input_schema = "recommendation"
    output_schema = "prompt_completion"

    def transform(self, data):
        data.require(schema=self.input_schema)
        rows = []
        for row in data.records:
            if row.get("task") not in (
                    "history_to_sid", "sid_to_title", "title_to_sid", "history_to_title"):
                raise ValueError("Unknown recommendation task")
            if data.role != "predict" and not isinstance(row.get("target"), str):
                raise ValueError("Labeled recommendation data requires string target")
            rows.append({**row, "prompt": "".join(task_prompt(row))})
        return DatasetView(rows, role=data.role, schema=self.output_schema)
