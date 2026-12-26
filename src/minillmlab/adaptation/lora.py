"""PEFT LoRA with optional sparse trainable vocabulary rows."""

from contextlib import contextmanager
from pathlib import Path

from .base import Adaptation, trainable_groups


def _token_targets(model, ids):
    """PEFT automatically shares trainable rows when the LM head is tied."""
    from torch import nn

    if not ids:
        return None
    embedding, head = model.get_input_embeddings(), model.get_output_embeddings()
    if (not isinstance(embedding, nn.Embedding) or not isinstance(head, nn.Linear)
            or head.bias is not None):
        raise ValueError("Trainable tokens require an embedding and a bias-free linear LM head")
    if (any(type(i) is not int or not 0 <= i < min(embedding.num_embeddings, head.out_features)
            for i in ids) or len(set(ids)) != len(ids)):
        raise ValueError("Trainable token IDs must be distinct indices in both vocabulary tables")
    tied = embedding.weight is head.weight
    if tied != model.config.tie_word_embeddings:
        raise ValueError("Embedding weight sharing differs from the model configuration")
    if tied:
        if not getattr(model, "_tied_weights_keys", None):
            raise ValueError("PEFT needs declared tied weights to share trainable tokens")
        return sorted(ids)
    names = {module: name for name, module in model.named_modules()}
    return {names[embedding]: sorted(ids), names[head]: sorted(ids)}


@contextmanager
def _linear_token_dimension(model):
    # PEFT 0.17.1 supports Linear in TrainableTokensLayer.forward but reads
    # embedding_dim during initialization of an independently trained LM head.
    from torch import nn

    head = model.get_output_embeddings()
    if isinstance(head, nn.Linear) and not hasattr(head, "embedding_dim"):
        head.embedding_dim = head.in_features
        try:
            yield
        finally:
            del head.embedding_dim
    else:
        yield


def _base_state(model):
    """Export the unmerged base without unloading adapters or copying the model."""
    from peft.tuners.lora import LoraLayer
    from peft.utils.other import TrainableTokensWrapper

    state = model.state_dict()
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            original = module.get_base_layer()
        elif isinstance(module, TrainableTokensWrapper):
            original = module.original_module
        else:
            continue
        prefix = name + "."
        for key in module.state_dict(prefix=prefix):
            del state[key]
        state.update(original.state_dict(prefix=prefix))
    return state


class LoRA(Adaptation):
    def __init__(self, rank=8, alpha=16, dropout=0.05, target_modules=("q_proj", "v_proj")):
        self.rank = rank
        self.alpha = alpha
        self.dropout = dropout
        self.target_modules = target_modules

    def validate(self):
        if any(type(n) is not int or n < 1 for n in (self.rank, self.alpha)):
            raise ValueError("LoRA rank and alpha must be positive integers")
        if type(self.dropout) not in (float, int) or not 0 <= self.dropout < 1:
            raise ValueError("LoRA dropout must be in [0, 1)")
        targets = self.target_modules
        if (not isinstance(targets, (tuple, list)) or not targets
                or any(not isinstance(t, str) or not t.strip() for t in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("LoRA target_modules must be distinct nonempty module names")

    def apply(self, model, *, token_ids=(), gradient_checkpointing=False):
        self.validate()
        from peft import LoraConfig, TaskType, get_peft_model

        if getattr(model, "peft_config", None):
            raise ValueError("The model already contains an adapter")
        names = dict(model.named_modules(remove_duplicate=False))
        for target in self.target_modules:
            layers = [layer for name, layer in names.items()
                      if name == target or name.endswith("." + target)]
            if not layers:
                raise ValueError(f"LoRA target module not found: {target}")
            if len(set(layers)) != len(layers):
                raise ValueError(f"Register shared LoRA target {target} once and reuse it in forward")
        ids = list(token_ids)
        config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=self.rank, lora_alpha=self.alpha,
                            lora_dropout=self.dropout, target_modules=list(self.target_modules),
                            trainable_token_indices=_token_targets(model, ids))
        with _linear_token_dimension(model):
            adapted = get_peft_model(model, config)
        if gradient_checkpointing and not ids:
            # Reentrant checkpointing needs a grad-bearing input even if the
            # embedding weights themselves remain frozen.
            adapted.enable_input_require_grads()
        groups = trainable_groups(adapted)
        if not groups["lora"] or groups["other"] or (ids and not groups["tokens"]):
            raise ValueError(f"Unexpected trainable parameters after LoRA injection: {groups}")
        return adapted

    def save(self, model, path):
        base = model.get_base_model()
        base.save_pretrained(path, state_dict=_base_state(base))
        # The frozen vocabulary is already in the base. Only the selected
        # trained rows belong in the adapter, even after vocabulary expansion.
        model.save_pretrained(Path(path) / "adapter", save_embedding_layers=False)

    def load(self, model, path):
        from peft import PeftModel
        with _linear_token_dimension(model):
            adapted = PeftModel.from_pretrained(model, Path(path) / "adapter", local_files_only=True)
        return adapted.requires_grad_(False).eval()
