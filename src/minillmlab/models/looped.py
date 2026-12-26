"""Single-block Qwen2 fixture for fixed-depth recurrence without a KV cache."""

from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM


class LoopedQwen2Config(Qwen2Config):
    model_type = "looped_qwen2"

    def __init__(self, num_loops=2, **kwargs):
        if type(num_loops) is not int or num_loops < 1:
            raise ValueError("num_loops must be a positive integer")
        layers = kwargs.get("num_hidden_layers", 1)
        if type(layers) is not int or layers != 1:
            raise ValueError("looped_qwen2 supports one physical layer")
        defaults = dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=True,
                        max_position_embeddings=1024)
        super().__init__(**{**defaults, **kwargs, "use_cache": False})
        self.num_loops = num_loops
        self.supports_kv_cache = False


class _RepeatedLayer(nn.Module):
    def __init__(self, block, num_loops):
        super().__init__()
        self.block = block
        self.attention_type = block.attention_type
        self.num_loops = num_loops

    def forward(self, hidden_states, **kwargs):
        if kwargs.get("use_cache") or kwargs.get("past_key_values") is not None:
            raise ValueError("looped_qwen2 does not support KV cache")
        for _ in range(self.num_loops):
            hidden_states = self.block(hidden_states, **kwargs)
        return hidden_states


class LoopedQwen2ForCausalLM(Qwen2ForCausalLM):
    config_class = LoopedQwen2Config
    supports_kv_cache = False

    def __init__(self, config):
        super().__init__(config)
        # A single registration gives safetensors and PEFT one canonical parameter path.
        self.model.layers[0] = _RepeatedLayer(self.model.layers[0], config.num_loops)
