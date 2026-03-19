# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# Autoformer 解耦用工具：纯 PyTorch，不依赖 transformers。

import os
import json
import math
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple


# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
        self.output_attentions = kwargs.pop("output_attentions", False)
        self.output_hidden_states = kwargs.pop("output_hidden_states", False)
        self.use_return_dict = kwargs.pop("use_return_dict", True)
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

    def __getitem__(self, k):
        if isinstance(k, str):
            return getattr(self, k)
        return self.to_tuple()[k]


class BaseModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class SampleTSPredictionOutput(ModelOutput):
    def __init__(self, sequences=None):
        self.sequences = sequences


class Seq2SeqTSPredictionOutput(ModelOutput):
    def __init__(self, loss=None, params=None, past_key_values=None, decoder_hidden_states=None,
                 decoder_attentions=None, cross_attentions=None, encoder_last_hidden_state=None,
                 encoder_hidden_states=None, encoder_attentions=None, loc=None, scale=None, static_features=None):
        self.loss = loss
        self.params = params
        self.past_key_values = past_key_values
        self.decoder_hidden_states = decoder_hidden_states
        self.decoder_attentions = decoder_attentions
        self.cross_attentions = cross_attentions
        self.encoder_last_hidden_state = encoder_last_hidden_state
        self.encoder_hidden_states = encoder_hidden_states
        self.encoder_attentions = encoder_attentions
        self.loc = loc
        self.scale = scale
        self.static_features = static_features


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
        if hasattr(config, "decoder_layers"):
            num_layers = config.decoder_layers
        self.layers = [_DynamicLayer() for _ in range(num_layers)]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        return self.layers[layer_idx].update(key_states, value_states, cache_kwargs)

    def get_seq_length(self, layer_idx=0):
        if layer_idx < len(self.layers):
            return self.layers[layer_idx].get_seq_length()
        return 0

    def __len__(self):
        return len(self.layers)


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


# ---------- Masking ----------
def create_bidirectional_mask(config, inputs_embeds=None, attention_mask=None, encoder_hidden_states=None, **kwargs):
    """Create bidirectional attention mask for encoder."""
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


# ---------- Attention / Layers ----------
class FlashAttentionKwargs:
    pass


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


# ---------- Time Series Distribution Outputs ----------
class StudentTOutput:
    def __init__(self, dim=1):
        self.dim = dim
        self.event_shape = () if dim == 1 else (dim,)

    def get_parameter_projection(self, input_size):
        return torch.nn.Linear(input_size, 3 * self.dim)

    def distribution(self, params, loc=None, scale=None):
        # Simplified: return a normal distribution for testing
        # In real implementation, this would be a Student-T distribution
        loc_val = loc if loc is not None else 0
        scale_val = scale if scale is not None else 1
        # Expand loc and scale to match params shape if needed
        if isinstance(params, torch.Tensor) and isinstance(loc_val, torch.Tensor):
            if loc_val.dim() < params.dim():
                loc_val = loc_val.unsqueeze(1)  # Add prediction_length dimension
            if loc_val.dim() < params.dim():
                loc_val = loc_val.unsqueeze(-1)  # Add parameter dimension
        if isinstance(params, torch.Tensor) and isinstance(scale_val, torch.Tensor):
            if scale_val.dim() < params.dim():
                scale_val = scale_val.unsqueeze(1)
            if scale_val.dim() < params.dim():
                scale_val = scale_val.unsqueeze(-1)
        return torch.distributions.Normal(loc=loc_val, scale=scale_val)


class NormalOutput:
    def __init__(self, dim=1):
        self.dim = dim
        self.event_shape = () if dim == 1 else (dim,)

    def get_parameter_projection(self, input_size):
        return torch.nn.Linear(input_size, 2 * self.dim)

    def distribution(self, params, loc=None, scale=None):
        loc_val = loc if loc is not None else 0
        scale_val = scale if scale is not None else 1
        if isinstance(params, torch.Tensor) and isinstance(loc_val, torch.Tensor):
            if loc_val.dim() < params.dim():
                loc_val = loc_val.unsqueeze(1)
            if loc_val.dim() < params.dim():
                loc_val = loc_val.unsqueeze(-1)
        if isinstance(params, torch.Tensor) and isinstance(scale_val, torch.Tensor):
            if scale_val.dim() < params.dim():
                scale_val = scale_val.unsqueeze(1)
            if scale_val.dim() < params.dim():
                scale_val = scale_val.unsqueeze(-1)
        return torch.distributions.Normal(loc=loc_val, scale=scale_val)


class NegativeBinomialOutput:
    def __init__(self, dim=1):
        self.dim = dim
        self.event_shape = () if dim == 1 else (dim,)

    def get_parameter_projection(self, input_size):
        return torch.nn.Linear(input_size, 2 * self.dim)

    def distribution(self, params, loc=None, scale=None):
        # Simplified
        loc_val = loc if loc is not None else 0
        scale_val = scale if scale is not None else 1
        if isinstance(params, torch.Tensor) and isinstance(loc_val, torch.Tensor):
            if loc_val.dim() < params.dim():
                loc_val = loc_val.unsqueeze(1)
            if loc_val.dim() < params.dim():
                loc_val = loc_val.unsqueeze(-1)
        if isinstance(params, torch.Tensor) and isinstance(scale_val, torch.Tensor):
            if scale_val.dim() < params.dim():
                scale_val = scale_val.unsqueeze(1)
            if scale_val.dim() < params.dim():
                scale_val = scale_val.unsqueeze(-1)
        return torch.distributions.Normal(loc=loc_val, scale=scale_val)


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


def torch_compilable_check(*args, **kwargs):
    pass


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


def weighted_average(input_tensor: torch.Tensor, weights: torch.Tensor | None = None, dim=None) -> torch.Tensor:
    """
    Computes the weighted average of a given tensor across a given `dim`, masking values associated with weight zero,
    meaning instead of `nan * 0 = nan` you will get `0 * 0 = 0`.
    """
    if weights is not None:
        weighted_tensor = torch.where(weights != 0, input_tensor * weights, torch.zeros_like(input_tensor))
        sum_weights = torch.clamp(weights.sum(dim=dim) if dim else weights.sum(), min=1.0)
        return (weighted_tensor.sum(dim=dim) if dim else weighted_tensor.sum()) / sum_weights
    else:
        return input_tensor.mean(dim=dim)


def nll(input: torch.distributions.Distribution, target: torch.Tensor) -> torch.Tensor:
    """
    Computes the negative log likelihood loss from input distribution with respect to target.
    """
    return -input.log_prob(target)


def filter_out_non_signature_kwargs(kwargs=None, fn=None):
    if fn is not None:
        return fn
    def dec(f):
        return f
    return dec


def torch_int(x):
    return int(x)


# ---------- Model Base Class ----------
class PreTrainedModel(torch.nn.Module):
    config_class = None
    base_model_prefix = "model"
    main_input_name = "input_ids"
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

    def get_decoder(self):
        return getattr(self, "decoder", None)

    def get_encoder(self):
        return getattr(self, "encoder", None)


class GenerationMixin:
    pass


# ---------- Logging ----------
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
