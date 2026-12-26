"""MiniLLMLab public API. Importing contracts does not load model dependencies."""

from .artifacts import ArtifactStore
from .context import RunContext
from .evaluation import EvaluationProtocol
from .registry import ComponentRegistry, components
from .core import Component, DatasetBuilder, DatasetView, Estimator, Transformer
from .pipeline import Pipeline
from .tasks import RecommendationTask, TextTask
from .sft import SFT
from .experiment import Experiment
from .group import ExperimentGroup
from .recommendation import CatalogDecoder, RecommendationBuilder, RecommendationEvaluator
from .recommendation.modeling import SIDAdapter

__version__ = "0.2.0"

for _name, _component in (
        ("text", TextTask), ("recommendation", RecommendationTask), ("sft", SFT),
        ("catalog_decoder", CatalogDecoder), ("sid", SIDAdapter),
        ("recommendation_builder", RecommendationBuilder)):
    components.register(_name, _component)

__all__ = ["ArtifactStore", "RunContext", "EvaluationProtocol", "ComponentRegistry", "components",
           "Component", "DatasetBuilder", "DatasetView", "Estimator", "Transformer",
           "Pipeline", "TextTask", "RecommendationTask", "SFT", "Experiment", "ExperimentGroup", "__version__",
           "CatalogDecoder", "RecommendationBuilder", "RecommendationEvaluator"]
