# 解耦用工具：纯 PyTorch，零依赖 transformers。

import os
import json
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple
from dataclasses import dataclass

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self):
        """Convert config to dictionary, handling nested configs."""
        config_dict = {}
        for key, value in self.__dict__.items():
            if key == "kwargs":
                continue
            if isinstance(value, PreTrainedConfig):
                config_dict[key] = value.to_dict()
            else:
                config_dict[key] = value
        return config_dict

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        config_dict = self.to_dict()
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


@dataclass
class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


@dataclass
class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    last_hidden_state: torch.Tensor = None
    pooler_output: torch.Tensor = None
    past_key_values: Any = None
    hidden_states: Tuple[torch.Tensor] = None
    attentions: Tuple[torch.Tensor] = None
    cross_attentions: Tuple[torch.Tensor] = None


@dataclass
class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    last_hidden_state: torch.Tensor = None
    past_key_values: Any = None
    hidden_states: Tuple[torch.Tensor] = None
    attentions: Tuple[torch.Tensor] = None
    cross_attentions: Tuple[torch.Tensor] = None


@dataclass
class MaskedLMOutput(ModelOutput):
    loss: torch.Tensor = None
    logits: torch.Tensor = None
    hidden_states: Tuple[torch.Tensor] = None
    attentions: Tuple[torch.Tensor] = None


@dataclass
class SequenceClassifierOutput(ModelOutput):
    loss: torch.Tensor = None
    logits: torch.Tensor = None
    hidden_states: Tuple[torch.Tensor] = None
    attentions: Tuple[torch.Tensor] = None


@dataclass
class BridgeTowerModelOutput(ModelOutput):
    text_features: torch.Tensor = None
    image_features: torch.Tensor = None
    pooler_output: torch.Tensor = None
    hidden_states: Tuple[torch.Tensor] = None
    attentions: Tuple[torch.Tensor] = None


@dataclass
class BridgeTowerContrastiveOutput(ModelOutput):
    loss: torch.Tensor = None
    logits: torch.Tensor = None
    text_embeds: torch.Tensor = None
    image_embeds: torch.Tensor = None
    cross_embeds: torch.Tensor = None
    hidden_states: Tuple[torch.Tensor] = None
    attentions: Tuple[torch.Tensor] = None


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def update(self, *args, **kwargs): pass
    def get_seq_length(self, layer_idx=0): return 0
    def get_max_length(self): return None


class DynamicCache(Cache):
    def __init__(self, config=None):
        super().__init__()
        self.config = config


class EncoderDecoderCache(Cache):
    """Stub for encoder-decoder models."""
    def __init__(self):
        super().__init__()
        self.self_attention_cache = DynamicCache()
        self.cross_attention_cache = DynamicCache()
        self.is_updated = {}


# ---------- Masking ----------
def create_causal_mask(config, inputs_embeds, attention_mask, cache_position, past_key_values):
    """Create causal attention mask for decoder."""
    batch_size, seq_len = inputs_embeds.shape[:2]
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    mask = torch.zeros(batch_size, 1, seq_len, seq_len, dtype=dtype, device=device)
    # Add causal mask
    causal_mask = torch.triu(torch.ones(seq_len, seq_len, dtype=dtype, device=device), diagonal=1)
    mask = mask + causal_mask * -10000.0
    return mask


def create_bidirectional_mask(config, inputs_embeds, attention_mask, encoder_hidden_states=None):
    """Create bidirectional attention mask for encoder."""
    if attention_mask is None:
        return None
    batch_size, seq_len = attention_mask.shape
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    # Convert attention mask to additive mask
    extended_mask = attention_mask[:, None, None, :].to(dtype=dtype)
    extended_mask = (1.0 - extended_mask) * -10000.0
    return extended_mask


# ---------- Attention ----------
class Unpack:
    pass


class TransformersKwargs:
    pass


def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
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


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "gelu_new": gelu,
    "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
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

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def post_init(self, *args, **kwargs):
        pass


class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()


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


def can_return_tuple(f):
    return f


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def torch_int(x):
    return int(x)


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    """Chunk forward along chunk_dim if chunk_size > 0."""
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    chunks = torch.split(tensor, chunk_size, dim=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return torch.cat(outputs, dim=dim)
