# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# ALIGN 解耦用工具：纯 PyTorch，不依赖 transformers。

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


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutput(ModelOutput):
    pass


class BaseModelOutputWithNoAttention(ModelOutput):
    """Base class for model outputs without attention weights (e.g. vision backbones)."""
    def __init__(self, last_hidden_state=None, hidden_states=None, **kwargs):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        for k, v in kwargs.items():
            setattr(self, k, v)


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPoolingAndNoAttention(ModelOutput):
    """Base class for model outputs with pooling but no attention (e.g. EfficientNet-style vision)."""
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, **kwargs):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        for k, v in kwargs.items():
            setattr(self, k, v)


class MaskedLMOutput(ModelOutput):
    pass


class MultipleChoiceModelOutput(ModelOutput):
    pass


class QuestionAnsweringModelOutput(ModelOutput):
    pass


class SequenceClassifierOutput(ModelOutput):
    pass


class TokenClassifierOutput(ModelOutput):
    pass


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
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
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


def swish(x):
    return x * torch.sigmoid(x)


def mish(x):
    return x * torch.tanh(torch.nn.functional.softplus(x))


def relu(x):
    return torch.nn.functional.relu(x)


def selu(x):
    return torch.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "swish": swish,
    "mish": mish,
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


def can_return_tuple(f):
    return f


class initialization:
    normal_ = staticmethod(torch.nn.init.normal_)
    zeros_ = staticmethod(torch.nn.init.zeros_)
    ones_ = staticmethod(torch.nn.init.ones_)
    constant_ = staticmethod(torch.nn.init.constant_)
    xavier_uniform_ = staticmethod(torch.nn.init.xavier_uniform_)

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
        return next(self.parameters()).dtype

    def invert_attention_mask(self, attention_mask):
        if attention_mask.dim() == 2:
            extended = attention_mask[:, None, None, :].to(dtype=self.dtype)
        elif attention_mask.dim() == 3:
            extended = attention_mask[:, None, :, :].to(dtype=self.dtype)
        else:
            extended = attention_mask.to(dtype=self.dtype)
        return (1.0 - extended) * -10000.0

    def get_extended_attention_mask(self, attention_mask, input_shape, dtype=None):
        if dtype is None:
            dtype = self.dtype
        if attention_mask.dim() == 3:
            extended_attention_mask = attention_mask[:, None, :, :]
        elif attention_mask.dim() == 2:
            extended_attention_mask = attention_mask[:, None, None, :]
        else:
            raise ValueError(
                f"Wrong shape for attention_mask (shape {attention_mask.shape})"
            )
        extended_attention_mask = extended_attention_mask.to(dtype=dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * torch.finfo(dtype).min
        return extended_attention_mask

    def warn_if_padding_and_no_attention_mask(self, input_ids, attention_mask):
        if attention_mask is not None or getattr(self.config, "pad_token_id", None) is None:
            return
        if self.config.pad_token_id in input_ids[:, [-1, 0]]:
            pass  # Could log warning; skip for decoupling

    def post_init(self, *args, **kwargs):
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


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    """Chunk forward along chunk_dim if chunk_size > 0."""
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    chunks = torch.split(tensor, chunk_size, dim=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return torch.cat(outputs, dim=dim)
