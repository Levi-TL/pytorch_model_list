# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# Arcee MindSpore utils: no torch, use mint.

import os
import json
from typing import Optional, Union, Dict, Any, List, Tuple, Callable
from contextlib import nullcontext

import mindspore
from mindspore import nn, mint
from mindspore import Parameter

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
        config_dict = {k: v for k, v in self.__dict__.items() if k != "kwargs"}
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


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class CausalLMOutputWithPast(ModelOutput):
    pass


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def update(self, key_states, value_states, layer_idx, cache_position=None, **kwargs):
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        return getattr(self, "_seen_tokens", 0)

    def get_max_length(self):
        return None


class DynamicCache(Cache):
    def __init__(self, config=None, **kwargs):
        super().__init__(config=config, **kwargs)
        self._seen_tokens = 0

    def update(self, key_states, value_states, layer_idx, cache_position=None, **kwargs):
        if isinstance(cache_position, dict):
            cache_position = cache_position.get("cache_position")
        if cache_position is not None and cache_position.size > 0:
            self._seen_tokens = int(float(cache_position.flatten()[-1])) + 1
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        return self._seen_tokens


# ---------- Rope / Masking ----------
class RopeParameters:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


ROPE_INIT_FUNCTIONS = {}


def dynamic_rope_update(f):
    return f


def _create_causal_mask_impl(config, inputs_embeds, attention_mask, cache_position, past_key_values, sliding_window=None, **kwargs):
    if attention_mask is not None and attention_mask.ndim == 4:
        return attention_mask
    batch, seq_len, _ = inputs_embeds.shape
    past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
    total_kv_len = seq_len + past_length
    dtype = inputs_embeds.dtype

    mask = mint.zeros((batch, 1, seq_len, total_kv_len), dtype=dtype)
    triu = mint.triu(mint.ones((seq_len, total_kv_len), dtype=dtype), diagonal=1)
    inf_val = mint.ones((batch, 1, seq_len, total_kv_len), dtype=dtype) * float("-inf")
    mask = mint.where(triu.reshape(1, 1, seq_len, total_kv_len) > 0, inf_val, mask)

    if sliding_window is not None:
        rows = mint.arange(seq_len).astype(mindspore.float32).reshape(seq_len, 1)
        cols = mint.arange(total_kv_len).astype(mindspore.float32).reshape(1, total_kv_len)
        sliding_invalid = cols < (rows - sliding_window + 1)
        inf_sliding = mint.ones((batch, 1, seq_len, total_kv_len), dtype=dtype) * float("-inf")
        mask = mint.where(sliding_invalid.reshape(1, 1, seq_len, total_kv_len), inf_sliding, mask)

    if attention_mask is not None and attention_mask.ndim == 2:
        extended = attention_mask.reshape(batch, 1, 1, -1).astype(dtype)
        inf_ext = mint.ones((batch, 1, seq_len, total_kv_len), dtype=dtype) * float("-inf")
        mask = mint.where(extended == 0, inf_ext, mask)

    return mask


def create_causal_mask(config=None, inputs_embeds=None, attention_mask=None, cache_position=None, past_key_values=None, position_ids=None, **kwargs):
    return _create_causal_mask_impl(config, inputs_embeds, attention_mask, cache_position, past_key_values)


# ---------- Integrations ----------
def use_kernel_forward_from_hub(*args, **kwargs):
    def dec(cls):
        return cls
    return dec


def use_kernel_func_from_hub(*args, **kwargs):
    def dec(fn):
        return fn
    return dec


def use_kernelized_func(fn):
    def dec(cls):
        return cls
    return dec


# ---------- Attention / Layers ----------
class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


class GenericForQuestionAnswering(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config


class GenericForSequenceClassification(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config


class GenericForTokenClassification(nn.Cell):
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config


def repeat_kv(hidden_states, n_rep: int):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    x = hidden_states.reshape(batch, num_key_value_heads, 1, slen, head_dim)
    x = mint.broadcast_to(x, (batch, num_key_value_heads, n_rep, slen, head_dim))
    return x.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    key_t = key_states.transpose(0, 1, 3, 2)
    attn_weights = mint.matmul(query, key_t) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = mint.softmax(attn_weights.astype(mindspore.float32), dim=-1).astype(query.dtype)
    attn_output = mint.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(0, 2, 1, 3)

    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}

    def get_interface(self, impl_name, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()


# ---------- Activations ----------
def gelu(x):
    coeff = (2.0 / 3.141592653589793) ** 0.5
    inner = x + 0.044715 * mint.pow(x, 3.0)
    return 0.5 * x * (1.0 + mint.tanh(inner * coeff))


def quick_gelu(x):
    return x * mint.sigmoid(1.702 * x)


def silu(x):
    return x * mint.sigmoid(x)


def relu(x):
    return mint.nn.functional.relu(x)


def selu(x):
    return mint.nn.functional.selu(x)


def relu2(x):
    relu_applied = mint.nn.functional.relu(x)
    return mint.pow(relu_applied, 2)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu,
    "quick_gelu": quick_gelu,
    "relu2": relu2,
}


# ---------- Utils ----------
def maybe_autocast(device_type="cpu", enabled=True):
    return nullcontext()


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def merge_with_config_defaults(f):
    return f


def capture_outputs(tie_last_hidden_states=True):
    if callable(tie_last_hidden_states):
        return tie_last_hidden_states
    def dec(f):
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return dec


def can_return_tuple(f):
    return f


class initialization:
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.normal(mean, std, size=tensor.shape).astype(tensor.dtype))

    @staticmethod
    def zeros_(tensor):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.zeros(tensor.shape, dtype=tensor.dtype))

    @staticmethod
    def ones_(tensor):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.ones(tensor.shape, dtype=tensor.dtype))

    @staticmethod
    def copy_(tensor, src):
        if hasattr(tensor, "set_data") and hasattr(src, "astype"):
            tensor.set_data(src.astype(tensor.dtype))


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        params = list(self.get_parameters())
        return params[0].dtype if params else mindspore.float32

    def post_init(self, *args, **kwargs):
        pass

    def _init_weights(self, module):
        if hasattr(module, "weight") and module.weight is not None:
            init.normal_(module.weight, mean=0.0, std=getattr(self.config, "initializer_range", 0.02))
        if hasattr(module, "bias") and module.bias is not None:
            init.zeros_(module.bias)


class GenerationMixin:
    pass
