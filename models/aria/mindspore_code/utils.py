# Aria MindSpore utils: no torch, use mint.

import os
import json
import numpy as np
from typing import Optional, Union, Dict, Any, List, Callable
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


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class CausalLMOutputWithPast(ModelOutput):
    pass


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kwargs):
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        return 0

    def get_max_length(self):
        return None


class DynamicCache(Cache):
    def __init__(self, config=None, **kwargs):
        super().__init__(config=config, **kwargs)
        self._seen_tokens = 0
        self._key_cache = {}
        self._value_cache = {}

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None, **kwargs):
        if layer_idx not in self._key_cache:
            self._key_cache[layer_idx] = key_states
            self._value_cache[layer_idx] = value_states
        else:
            self._key_cache[layer_idx] = mint.cat([self._key_cache[layer_idx], key_states], axis=-2)
            self._value_cache[layer_idx] = mint.cat([self._value_cache[layer_idx], value_states], axis=-2)
        self._seen_tokens = self._key_cache[layer_idx].shape[-2]
        return self._key_cache[layer_idx], self._value_cache[layer_idx]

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
class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


class Unpack:
    pass


class TransformersKwargs:
    pass


def repeat_kv(hidden_states, n_rep: int):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    x = hidden_states.reshape(batch, num_key_value_heads, 1, slen, head_dim)
    x = mint.broadcast_to(x, (batch, num_key_value_heads, n_rep, slen, head_dim))
    return x.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module, query, key, value, attention_mask, scaling: float, dropout: float = 0.0, **kwargs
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
    return mint.relu(x)


def selu(x):
    return mint.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu, "relu": relu, "silu": silu, "selu": selu,
    "gelu_new": gelu, "quick_gelu": quick_gelu,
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


def torch_compilable_check(cond, msg=""):
    if not cond:
        raise ValueError(msg)


def masked_scatter(tensor, mask, source):
    """Scatter elements from source into tensor where mask is True. Replaces torch masked_scatter."""
    flat = tensor.reshape(-1)
    flat_mask = mask.reshape(-1)
    src_flat = source.reshape(-1)
    idx = mint.nonzero(flat_mask.astype(mindspore.float32)).squeeze(-1)
    n = int(idx.shape[0])
    if n == 0:
        return tensor
    updates = src_flat[:n]
    from mindspore.ops import TensorScatterUpdate
    scatter = TensorScatterUpdate()
    out = scatter(flat, idx.reshape(-1, 1), updates)
    return out.reshape(tensor.shape)


def histc(input_tensor, bins, min_val=0, max_val=0):
    """Histogram (count per bin). Replaces torch.histc."""
    arr = input_tensor.asnumpy() if hasattr(input_tensor, "asnumpy") else input_tensor
    low, high = float(min_val), float(max_val)
    hist, _ = np.histogram(arr, bins=bins, range=(low, high + 1))
    return mindspore.Tensor(hist.astype(np.int32), dtype=mindspore.int32)


def index_copy(tensor, dim, index, source):
    """Copy source rows into tensor at index positions along dim. Replaces index_copy_."""
    from mindspore.ops import TensorScatterUpdate
    scatter = TensorScatterUpdate()
    if dim != 0:
        perm = list(range(tensor.ndim))
        perm[0], perm[dim] = dim, 0
        tensor = tensor.transpose(perm)
        source = source.transpose(perm)
    M, D = source.shape[0], source.shape[1]
    row_idx = index.reshape(-1, 1)
    col_idx = mint.arange(D, dtype=mindspore.int32).reshape(1, -1)
    row_expand = mint.broadcast_to(row_idx, (M, D))
    col_expand = mint.broadcast_to(col_idx, (M, D))
    indices = mint.stack([row_expand.reshape(-1), col_expand.reshape(-1)], dim=-1)
    updates = source.reshape(-1)
    out = scatter(tensor, indices, updates)
    if dim != 0:
        out = out.transpose(perm)
    return out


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
    def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
        if hasattr(tensor, "set_data"):
            t = mint.clip(mint.normal(mean, std, size=tensor.shape), a, b)
            tensor.set_data(t.astype(tensor.dtype))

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
