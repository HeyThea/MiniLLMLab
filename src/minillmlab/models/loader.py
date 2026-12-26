"""HF model construction. Only explicit Python registrations can add executable code."""

from copy import deepcopy
from functools import cache

from ..artifacts import model_fingerprint, object_digest
from .spec import ModelSpec


def parameter_stats(model):
    """Count distinct parameters once, including shared blocks and tied embeddings."""
    total = trainable = 0
    for parameter in model.parameters():
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return {"total": total, "trainable": trainable,
            "trainable_fraction": trainable / total if total else 0.0}


@cache
def _register_builtins():
    # Also called when a fresh process only knows the checkpoint path.
    from transformers import AutoConfig, AutoModelForCausalLM

    from .looped import LoopedQwen2Config, LoopedQwen2ForCausalLM
    AutoConfig.register(LoopedQwen2Config.model_type, LoopedQwen2Config)
    AutoModelForCausalLM.register(LoopedQwen2Config, LoopedQwen2ForCausalLM)


class ModelLoader:
    def __init__(self, model, *, local_files_only=True):
        if isinstance(model, dict):
            try:
                model = ModelSpec(**model)
            except TypeError as error:
                raise ValueError(f"Invalid model configuration: {error}") from error
        self.spec = model if isinstance(model, ModelSpec) else ModelSpec(pretrained=model)
        self.local_files_only = local_files_only

    def validate(self):
        self.spec.validate()
        if type(self.local_files_only) is not bool:
            raise ValueError("local_files_only must be a boolean")

    @staticmethod
    def register(architecture, config_class, model_class):
        """Register a local HF causal LM in each process that uses it."""
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            PretrainedConfig,
            PreTrainedModel,
        )
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        _register_builtins()
        if not isinstance(architecture, str) or not architecture.strip() or architecture in CONFIG_MAPPING:
            raise ValueError(f"Invalid or duplicate model architecture: {architecture}")
        if (not issubclass(config_class, PretrainedConfig) or config_class.model_type != architecture
                or not issubclass(model_class, PreTrainedModel) or model_class.config_class is not config_class):
            raise ValueError("Architecture, model_type and model.config_class must match")
        AutoConfig.register(architecture, config_class)
        AutoModelForCausalLM.register(config_class, model_class)

    def load(self, runtime):
        """Return a CPU model and left-padded tokenizer before any vocabulary adaptation."""
        self.validate()
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        _register_builtins()
        spec = self.spec
        source = {"local_files_only": self.local_files_only, "trust_remote_code": False}
        tokenizer = AutoTokenizer.from_pretrained(spec.tokenizer or spec.pretrained, **source)
        if tokenizer.eos_token_id is None:
            raise ValueError("SFT requires an EOS token")
        tokenizer.pad_token, tokenizer.padding_side = tokenizer.eos_token, "left"
        options = {"dtype": getattr(torch, runtime.parameter_dtype),
                   "attn_implementation": runtime.attention}
        if spec.pretrained is not None:
            config = AutoConfig.from_pretrained(spec.pretrained, **source)
            if spec.architecture and config.model_type != spec.architecture:
                raise ValueError("Pretrained model_type does not match requested architecture")
            model = AutoModelForCausalLM.from_pretrained(spec.pretrained, config=config, **source, **options)
        else:
            settings = {"vocab_size": len(tokenizer), "bos_token_id": tokenizer.bos_token_id,
                        "eos_token_id": tokenizer.eos_token_id, "pad_token_id": tokenizer.pad_token_id,
                        **deepcopy(spec.config)}
            settings.pop("model_type", None)
            config = AutoConfig.for_model(spec.architecture, **settings)
            model = AutoModelForCausalLM.from_config(config, trust_remote_code=False, **options)
        if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            raise ValueError("Tokenizer exceeds the model vocabulary")
        return model, tokenizer

    def fingerprint(self):
        spec = self.spec
        settings = spec.to_dict()
        source = model_fingerprint(spec.pretrained) if spec.pretrained else {}
        if spec.tokenizer and spec.tokenizer != spec.pretrained:
            source["tokenizer"] = model_fingerprint(spec.tokenizer)
        source.update(spec=settings, spec_sha256=object_digest(settings))
        return source
