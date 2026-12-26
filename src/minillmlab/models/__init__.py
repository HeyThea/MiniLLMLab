"""Model descriptions stay importable without training dependencies."""

from .loader import ModelLoader, parameter_stats
from .spec import ModelSpec

__all__ = ["ModelLoader", "ModelSpec", "parameter_stats"]
