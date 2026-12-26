"""Encode adaptation policies for recipes and inference checkpoints."""

from ..registry import components
from .base import Adaptation, FullFineTuning


def resolve_adaptation(value):
    if value is None:
        return FullFineTuning()
    if isinstance(value, str):
        value = {"kind": value}
    if isinstance(value, dict):
        options = dict(value)
        name = options.pop("kind", None)
        if not isinstance(name, str):
            raise ValueError("Adaptation requires a registered kind, e.g. full or lora")
        policy = components.resolve(name)
        if not issubclass(policy, Adaptation):
            raise ValueError(f"{name} is not a registered adaptation")
        try:
            value = policy(**options)
        except TypeError as error:
            raise ValueError(f"Invalid options for {name}: {error}") from error
    if not isinstance(value, Adaptation):
        raise ValueError("Expected a registered Adaptation")
    return value


def adaptation_config(value):
    policy = resolve_adaptation(value)
    policy.validate()
    return {"kind": components.name_of(policy), **policy.get_params(deep=False)}
