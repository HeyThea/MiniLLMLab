"""Serializable construction inputs for a causal language model."""

import json
from copy import deepcopy
from os import PathLike, fspath

from ..core import Component


class ModelSpec(Component):
    """Load pretrained weights or initialize an architecture with a tokenizer and config."""

    def __init__(self, pretrained=None, architecture=None, config=None, tokenizer=None):
        self.pretrained = fspath(pretrained) if isinstance(pretrained, PathLike) else pretrained
        self.architecture = architecture
        self.config = config
        self.tokenizer = fspath(tokenizer) if isinstance(tokenizer, PathLike) else tokenizer

    def validate(self):
        for field in ("pretrained", "architecture", "tokenizer"):
            value = getattr(self, field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{field} must be a nonempty string")
        if self.pretrained is not None:
            if self.config is not None:
                raise ValueError("config is only for initialization without pretrained weights")
        elif not self.architecture or not self.tokenizer or not isinstance(self.config, dict):
            raise ValueError("Initialization requires architecture, tokenizer and a config dictionary")
        if self.config is not None:
            if self.config.get("model_type", self.architecture) != self.architecture:
                raise ValueError("config.model_type must match architecture")
            try:
                json.dumps(self.config, allow_nan=False, sort_keys=True)
            except (TypeError, ValueError) as error:
                raise ValueError("Model config must be JSON serializable") from error

    def to_dict(self):
        self.validate()
        return deepcopy(self.get_params(deep=False))
