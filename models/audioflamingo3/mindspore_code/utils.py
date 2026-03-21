# MindSpore utils for audioflamingo3

import os
import json
import math
from typing import Optional, Union, Dict, Any, List, Tuple

import mindspore
from mindspore import nn, mint, ops, Tensor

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
    batch, seq_len = attention_mask.shape
    dtype = inputs_embeds.dtype

    # Create mask of zeros with correct shape
    mask = mint.zeros((batch, 1, seq_len, seq_len), dtype=dtype)

    # Expand attention_mask: (batch, seq_len) -> (batch, 1, 1, seq_len)
    attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
    attention_mask = attention_mask.to(dtype=dtype)

    # Where mask is 0, set to large negative value
    mask = mask + (1.0 - attention_mask) * -10000.0

    return mask


# ---------- Attention ----------
def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    """Standard eager attention implementation."""
    if scaling is None:
        scaling = query.shape[-1] ** -0.5

    # Compute attention weights: (batch, heads, tgt, src)
    key_transposed = ops.transpose(key, (0, 1, 3, 2))
    attn_weights = mint.matmul(query, key_transposed) * scaling

    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = mint.softmax(attn_weights, dim=-1)
    if dropout > 0 and getattr(module, 'training', False):
        attn_weights = ops.dropout(attn_weights, p=dropout)

    attn_output = mint.matmul(attn_weights, value)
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
    """GELU activation function using ops."""
    return ops.gelu(x)


def gelu_new(x):
    """New GELU activation (same as GELU in MindSpore)."""
    return ops.gelu(x)


def relu(x):
    return mint.relu(x)


def silu(x):
    return mint.silu(x)


def selu(x):
    return mint.selu(x)


def quick_gelu(x):
    """Quick GELU approximation."""
    return x * mint.sigmoid(1.702 * x)


ACT2FN = {
    "gelu": gelu,
    "gelu_new": gelu_new,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
class GradientCheckpointingLayer(nn.Cell):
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
class PreTrainedModel(nn.Cell):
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
        """Get dtype from first parameter."""
        params = list(self.get_parameters())
        if len(params) > 0:
            return params[0].dtype
        return mindspore.float32

    def post_init(self, *args, **kwargs):
        """Apply post-processing to the model."""
        self.init_weights()

    def init_weights(self):
        """Initialize weights."""
        for name, param in self.parameters_and_names():
            if 'weight' in name or 'kernel' in name:
                if 'norm' in name or 'ln' in name:
                    # LayerNorm weights initialize to 1
                    param.set_data(mint.ones_like(param))
                else:
                    # Normal init for other weights
                    param.set_data(Tensor(np.random.normal(0, 0.02, param.shape).astype(np.float32)))
            elif 'bias' in name:
                param.set_data(mint.zeros_like(param))


import numpy as np
