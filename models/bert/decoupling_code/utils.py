# Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
# BERT 解耦用工具：纯 PyTorch，不依赖 transformers。

import os
import json
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.chunk_size_feed_forward = kwargs.pop("chunk_size_feed_forward", 0)
        self.num_labels = kwargs.pop("num_labels", 2)
        self.problem_type = kwargs.pop("problem_type", None)
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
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

    def __getitem__(self, k):
        if isinstance(k, str):
            return getattr(self, k)
        return self.to_tuple()[k]


class BaseModelOutputWithPast(ModelOutput):
    pass


class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, past_key_values=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class CausalLMOutputWithCrossAttentions(ModelOutput):
    pass


class MaskedLMOutput(ModelOutput):
    pass


class MultipleChoiceModelOutput(ModelOutput):
    pass


class NextSentencePredictorOutput(ModelOutput):
    pass


class QuestionAnsweringModelOutput(ModelOutput):
    pass


class SequenceClassifierOutput(ModelOutput):
    pass


class TokenClassifierOutput(ModelOutput):
    pass


# ---------- Cache ----------
class Cache:
    def __init__(self, config=None, **kwargs):
        self.config = config
        for k, v in kwargs.items():
            setattr(self, k, v)

    def update(self, *args, **kwargs):
        pass

    def get_seq_length(self, layer_idx=0):
        return 0

    def get_mask_sizes(self, cache_position, layer_idx=0):
        return cache_position.shape[0], 0

    def get_max_length(self):
        return None


class _DynamicLayer:
    def __init__(self):
        self.keys = None
        self.values = None
        self.is_initialized = False

    def update(self, key_states, value_states, cache_kwargs=None):
        if not self.is_initialized or self.keys is None:
            self.keys = key_states
            self.values = value_states
            self.is_initialized = True
        else:
            self.keys = torch.cat([self.keys, key_states], dim=-2)
            self.values = torch.cat([self.values, value_states], dim=-2)
        return self.keys, self.values

    def get_seq_length(self):
        if not self.is_initialized or self.keys is None or self.keys.numel() == 0:
            return 0
        return self.keys.shape[-2]


class DynamicCache(Cache):
    def __init__(self, config=None, **kwargs):
        super().__init__(config=config, **kwargs)
        num_layers = getattr(config, "num_hidden_layers", 1) if config else 1
        self.layers = [_DynamicLayer() for _ in range(num_layers)]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx=0):
        if layer_idx < len(self.layers):
            return self.layers[layer_idx].get_seq_length()
        return 0

    def __len__(self):
        return len(self.layers)


class _CrossDynamicCache(DynamicCache):
    """DynamicCache used inside EncoderDecoderCache for cross-attention."""

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return super().update(key_states, value_states, layer_idx, cache_kwargs)


class EncoderDecoderCache(Cache):
    def __init__(self, self_attention_cache=None, cross_attention_cache=None, **kwargs):
        super().__init__(**kwargs)
        self.self_attention_cache = self_attention_cache
        self.cross_attention_cache = cross_attention_cache
        num = len(cross_attention_cache.layers) if cross_attention_cache else 0
        self.is_updated = {i: False for i in range(num)}

    def get_seq_length(self, layer_idx=0):
        if self.self_attention_cache is not None:
            return self.self_attention_cache.get_seq_length(layer_idx)
        return 0


def create_bidirectional_mask(config, inputs_embeds=None, attention_mask=None, encoder_hidden_states=None, **kwargs):
    """Create bidirectional attention mask for encoder (BERT style)."""
    if attention_mask is None:
        return None
    if attention_mask.dim() == 4:
        return attention_mask
    embeds = encoder_hidden_states if encoder_hidden_states is not None else inputs_embeds
    batch, seq_len = attention_mask.shape
    dtype = embeds.dtype if embeds is not None else attention_mask.dtype
    device = embeds.device if embeds is not None else attention_mask.device
    extended = attention_mask[:, None, None, :].to(dtype=dtype, device=device)
    return (1.0 - extended) * -10000.0


def create_causal_mask(
    config,
    inputs_embeds=None,
    attention_mask=None,
    cache_position=None,
    past_key_values=None,
    **kwargs,
):
    """Create causal (lower triangular) attention mask for decoder."""
    batch, q_len, _ = inputs_embeds.shape
    dtype = inputs_embeds.dtype
    device = inputs_embeds.device
    past_length = past_key_values.get_seq_length() if past_key_values is not None else 0
    kv_length = past_length + q_len
    causal_valid = torch.tril(
        torch.ones((q_len, kv_length), dtype=dtype, device=device),
        diagonal=past_length,
    )
    causal = (1.0 - causal_valid) * -10000.0
    causal = causal.unsqueeze(0).unsqueeze(0).expand(batch, 1, -1, -1)
    if attention_mask is not None and attention_mask.dim() == 2:
        ext = attention_mask[:, None, None, :].to(dtype=dtype, device=device)
        ext = (1.0 - ext) * -10000.0
        if ext.shape[-1] == kv_length:
            causal = causal + ext
        else:
            pad = kv_length - ext.shape[-1]
            ext = torch.nn.functional.pad(ext, (0, pad), value=0)
            causal = causal + ext
    return causal


# ---------- Attention / Layers ----------
class Unpack:
    pass


class TransformersKwargs:
    pass


class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()


def eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    scaling=None,
    dropout=0.0,
    **kwargs,
):
    if scaling is None:
        scaling = query.size(-1) ** -0.5
    attn_weights = torch.matmul(query, key.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    attn_output = attn_output.transpose(1, 2).contiguous()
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
    return 0.5 * x * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


def silu(x):
    return x * torch.sigmoid(x)


def relu(x):
    return torch.nn.functional.relu(x)


def selu(x):
    return torch.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu,
    "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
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


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    chunks = torch.split(tensor, chunk_size, dim=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return torch.cat(outputs, dim=dim)


class PreTrainedModel(torch.nn.Module):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def invert_attention_mask(self, attention_mask):
        if attention_mask.dim() == 2:
            extended = attention_mask[:, None, None, :].to(dtype=self.dtype)
        elif attention_mask.dim() == 3:
            extended = attention_mask[:, None, :, :].to(dtype=self.dtype)
        else:
            extended = attention_mask.to(dtype=self.dtype)
        return (1.0 - extended) * -10000.0

    def post_init(self, *args, **kwargs):
        pass

    def _init_weights(self, module):
        pass


class _Logger:
    def debug(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def error(self, *a, **k):
        pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()


class GenerationMixin:
    pass
