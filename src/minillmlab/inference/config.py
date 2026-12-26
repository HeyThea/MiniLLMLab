"""Resolve generation options against the capabilities of a loaded model."""

from ..core import Component


class GenerationConfig(Component):
    """Use the model's cache capability by default, independently of training settings."""

    def __init__(self, use_cache=None):
        self.use_cache = use_cache

    @classmethod
    def from_config(cls, value):
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict) and value.keys() <= {"use_cache"}:
            return cls(**value)
        raise ValueError("Expected GenerationConfig or a mapping with use_cache")

    def validate(self):
        if self.use_cache is not None and type(self.use_cache) is not bool:
            raise ValueError("use_cache must be a boolean or None")


def generation_metadata(model, generation=None):
    """Return the effective generation settings for decoding and experiment records."""
    generation = GenerationConfig.from_config(generation)
    generation.validate()
    # SFT disables config.use_cache during training, even for cache-capable models.
    config = getattr(model, "config", None)
    supported = getattr(model, "supports_kv_cache", getattr(config, "supports_kv_cache", True))
    if generation.use_cache and not supported:
        raise ValueError("use_cache=True requested for a model without KV cache support")
    return {"use_cache": supported if generation.use_cache is None else generation.use_cache}
