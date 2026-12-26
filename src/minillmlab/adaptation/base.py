"""Parameter policies applied after vocabulary expansion and before training."""

from ..core import Component


def trainable_groups(model):
    """Count each physical parameter once, even when weights are tied."""
    counts = {"lora": 0, "tokens": 0, "other": 0}
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            group = ("tokens" if ".trainable_tokens_delta." in name else
                     "lora" if ".lora_" in name else "other")
            counts[group] += parameter.numel()
    return counts


class Adaptation(Component):
    def validate(self):
        """Check configuration without importing the training dependencies."""

    def apply(self, model, *, token_ids=(), gradient_checkpointing=False):
        """Return the training model. Token IDs identify rows added by the task."""
        raise NotImplementedError

    def save(self, model, path):
        """Write a standalone HF base at path and any additional adapter weights."""
        raise NotImplementedError

    def load(self, model, path):
        """Restore the inference model given the base loaded from path."""
        raise NotImplementedError


class FullFineTuning(Adaptation):
    def apply(self, model, *, token_ids=(), gradient_checkpointing=False):
        return model.requires_grad_(True)

    def save(self, model, path):
        model.save_pretrained(path)

    def load(self, model, path):
        return model
