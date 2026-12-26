"""MiniLLMLab public API. Importing contracts does not load model dependencies."""

from .adaptation import Adaptation, FullFineTuning, LoRA
from .artifacts import ArtifactStore
from .context import RunContext
from .core import Component, DatasetBuilder, DatasetView, Estimator, Transformer
from .evaluation import EvaluationProtocol
from .experiment import Experiment
from .group import ExperimentGroup
from .inference import GenerationConfig
from .models import ModelLoader, ModelSpec
from .pipeline import Pipeline
from .recommendation import (
    CatalogDecoder,
    RecommendationBuilder,
    RecommendationEvaluator,
)
from .recommendation.modeling import SIDAdapter
from .registry import ComponentRegistry, components
from .sft import SFT
from .tasks import RecommendationTask, TextTask

__version__ = "0.2.0"

for _name, _component in (
        ("text", TextTask), ("recommendation", RecommendationTask), ("sft", SFT),
        ("full", FullFineTuning), ("lora", LoRA),
        ("catalog_decoder", CatalogDecoder), ("sid", SIDAdapter),
        ("recommendation_builder", RecommendationBuilder)):
    components.register(_name, _component)

__all__ = ["ArtifactStore", "RunContext", "EvaluationProtocol", "ComponentRegistry", "components",
           "Component", "DatasetBuilder", "DatasetView", "Estimator", "Transformer",
           "ModelSpec", "ModelLoader", "Adaptation", "FullFineTuning", "LoRA", "GenerationConfig",
           "Pipeline", "TextTask", "RecommendationTask", "SFT", "Experiment", "ExperimentGroup", "__version__",
           "CatalogDecoder", "RecommendationBuilder", "RecommendationEvaluator"]
