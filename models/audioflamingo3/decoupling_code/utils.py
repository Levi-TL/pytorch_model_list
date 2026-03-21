# Decoupled utils for audioflamingo3 - pure PyTorch, zero external dependencies

import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Dict, Any, List, Tuple

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        config_dict = self.__dict__.copy()
        config_dict.pop("kwargs", None)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs):
        if os.path.isdir(pretrained_model_name_or_path):
            config_path = os.path.join(pretrained_model_name_or_path, "config.json")
        else:
            config_path = pretrained_model_name_or_path
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        config_dict.update(kwargs)
        return cls(**config_dict)


class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


class BaseModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class CausalLMOutputWithPast(ModelOutput):
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def update(self, *args, **kwargs): pass
    def get_seq_length(self, layer_idx=0): return 0
    def get_max_length(self): return None


class DynamicCache(Cache):
    pass


class EncoderDecoderCache(Cache):
    """Stub for encoder-decoder models."""
    self_attention_cache = None
    cross_attention_cache = None
    is_updated = {}

    def __init__(self):
        self.layers = []


# ---------- Masking ----------
def create_bidirectional_mask(config, inputs_embeds, attention_mask):
    """Create bidirectional attention mask for encoder."""
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    batch, seq_len = attention_mask.shape

    # Convert attention mask to attention bias
    # attention_mask: (batch, seq_len) with 1 for valid tokens, 0 for padding
    # Output: (batch, 1, seq_len, seq_len) with 0 for valid, -inf for masked
    mask = torch.zeros(batch, 1, seq_len, seq_len, dtype=dtype, device=device)

    # Expand attention_mask to (batch, 1, 1, seq_len)
    attention_mask = attention_mask.unsqueeze(1).unsqueeze(2).to(dtype=dtype)

    # Where mask is 0, set to large negative value
    mask = mask + (1.0 - attention_mask) * -10000.0

    return mask


# ---------- Attention ----------
def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    """Standard eager attention implementation."""
    if scaling is None:
        scaling = query.size(-1) ** -0.5

    attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}
    def get_interface(self, impl_name, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()
ALL_ATTENTION_FUNCTIONS._impls["eager"] = eager_attention_forward


# ---------- Activations ----------
def gelu(x):
    """GELU activation function."""
    return F.gelu(x)


def gelu_new(x):
    """New GELU activation (same as GELU in modern PyTorch)."""
    return F.gelu(x)


def relu(x):
    return F.relu(x)


def silu(x):
    return F.silu(x)


def selu(x):
    return F.selu(x)


def quick_gelu(x):
    """Quick GELU approximation."""
    return x * torch.sigmoid(1.702 * x)


ACT2FN = {
    "gelu": gelu,
    "gelu_new": gelu_new,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
class GradientCheckpointingLayer(nn.Module):
    """Base layer that supports gradient checkpointing."""
    def __init__(self):
        super().__init__()


class FlashAttentionKwargs:
    """Stub for flash attention kwargs."""
    pass


class Unpack:
    """Type hint for unpacking kwargs."""
    pass


class TransformersKwargs:
    """Stub for transformers kwargs."""
    pass


def auto_docstring(func=None, **kwargs):
    """Decorator that adds docstring automatically."""
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def merge_with_config_defaults(f):
    """Decorator that merges config defaults."""
    return f


def capture_outputs(tie_last_hidden_states=True):
    """Decorator that captures outputs."""
    if callable(tie_last_hidden_states):
        return tie_last_hidden_states
    def dec(f):
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return dec


def can_return_tuple(f):
    """Decorator that allows returning tuples."""
    return f


# ---------- Logging ----------
class _Logger:
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def warning_once(self, *a, **k): pass
    def error(self, *a, **k): pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()


# ---------- PreTrainedModel Base ----------
class PreTrainedModel(nn.Module):
    """Base class for all models."""
    config_class = None
    base_model_prefix = "model"
    supports_gradient_checkpointing = False

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    @property
    def device(self):
        return next(self.parameters()).device

    def post_init(self, *args, **kwargs):
        """Apply post-processing to the model."""
        self.init_weights()

    def init_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, std=0.02)


class GenerationMixin:
    """Mixin for generation capabilities."""
    pass


# ---------- Generation Utils ----------
def prepare_inputs_for_generation(*args, **kwargs):
    """Prepare inputs for generation."""
    return kwargs
