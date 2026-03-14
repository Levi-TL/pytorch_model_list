# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# Arcee 解耦用工具：纯 PyTorch，不依赖 transformers。

import os
import json
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple, Callable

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
        self._key_cache = []
        self._value_cache = []

    def update(self, key_states, value_states, layer_idx, cache_position=None, **kwargs):
        if isinstance(cache_position, dict):
            cache_position = cache_position.get("cache_position")
        if cache_position is not None and hasattr(cache_position, "numel"):
            self._seen_tokens = int(cache_position[-1].item()) + 1 if cache_position.numel() > 0 else 0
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
    if attention_mask is not None and attention_mask.dim() == 4:
        return attention_mask
    batch, seq_len, _ = inputs_embeds.shape
    past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
    total_kv_len = seq_len + past_length
    dtype = inputs_embeds.dtype
    device = inputs_embeds.device

    mask = torch.zeros(batch, 1, seq_len, total_kv_len, dtype=dtype, device=device)
    triu = torch.triu(torch.ones(seq_len, total_kv_len, dtype=dtype, device=device), diagonal=1)
    mask = mask.masked_fill(triu.bool().unsqueeze(0).unsqueeze(0), float("-inf"))

    if sliding_window is not None:
        rows = torch.arange(seq_len, device=device, dtype=torch.float).view(seq_len, 1)
        cols = torch.arange(total_kv_len, device=device, dtype=torch.float).view(1, total_kv_len)
        sliding_invalid = cols < (rows - sliding_window + 1)
        mask = mask.masked_fill(sliding_invalid.unsqueeze(0).unsqueeze(0), float("-inf"))

    if attention_mask is not None and attention_mask.dim() == 2:
        extended = attention_mask[:, None, None, :].to(dtype=dtype)
        mask = mask.masked_fill(extended == 0, float("-inf"))

    return mask


def create_causal_mask(config=None, inputs_embeds=None, attention_mask=None, cache_position=None, past_key_values=None, position_ids=None, **kwargs):
    return _create_causal_mask_impl(config, inputs_embeds, attention_mask, cache_position, past_key_values)


# ---------- Integrations (identity decorators) ----------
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
class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()


class Unpack:
    pass


class TransformersKwargs:
    pass


class GenericForQuestionAnswering(torch.nn.Module):
    """Stub for question answering head mixin."""
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config


class GenericForSequenceClassification(torch.nn.Module):
    """Stub for sequence classification head mixin."""
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config


class GenericForTokenClassification(torch.nn.Module):
    """Stub for token classification head mixin."""
    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}

    def get_interface(self, impl_name, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()


# ---------- Activations ----------
def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


def silu(x):
    return x * torch.sigmoid(x)


def relu(x):
    return torch.nn.functional.relu(x)


def selu(x):
    return torch.nn.functional.selu(x)


def relu2(x):
    """ReLU squared activation: relu(x)^2."""
    relu_applied = torch.nn.functional.relu(x)
    return torch.square(relu_applied)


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
    from contextlib import nullcontext
    if device_type == "cuda" and enabled:
        return torch.cuda.amp.autocast(enabled=True)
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
    normal_ = staticmethod(torch.nn.init.normal_)
    zeros_ = staticmethod(torch.nn.init.zeros_)
    ones_ = staticmethod(torch.nn.init.ones_)
    trunc_normal_ = staticmethod(torch.nn.init.trunc_normal_)

    @staticmethod
    def copy_(tensor, other):
        with torch.no_grad():
            tensor.copy_(other)


init = initialization


class PreTrainedModel(torch.nn.Module):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        params = list(self.parameters())
        return params[0].dtype if params else torch.float32

    def post_init(self, *args, **kwargs):
        pass

    def _init_weights(self, module):
        if hasattr(module, "weight") and module.weight is not None:
            torch.nn.init.normal_(module.weight, mean=0.0, std=getattr(self.config, "initializer_range", 0.02))
        if hasattr(module, "bias") and module.bias is not None:
            torch.nn.init.zeros_(module.bias)


class GenerationMixin:
    pass
