"""MindSpore utilities for CANINE model."""

import os
import json
import math
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple

import mindspore
from mindspore import nn, mint
from mindspore.common import initializer


# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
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

    def __getitem__(self, item):
        if isinstance(item, int):
            return getattr(self, self.keys()[item])
        return getattr(self, item)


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


class SequenceClassifierOutput(ModelOutput):
    def __init__(self, loss=None, logits=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class MultipleChoiceModelOutput(ModelOutput):
    def __init__(self, loss=None, logits=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class TokenClassifierOutput(ModelOutput):
    def __init__(self, loss=None, logits=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.hidden_states = hidden_states
        self.attentions = attentions


class QuestionAnsweringModelOutput(ModelOutput):
    def __init__(self, loss=None, start_logits=None, end_logits=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.start_logits = start_logits
        self.end_logits = end_logits
        self.hidden_states = hidden_states
        self.attentions = attentions


# ---------- Activations ----------
def gelu(x):
    return 0.5 * x * (1.0 + mint.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * mint.pow(x, 3.0))))


def quick_gelu(x):
    return x * mint.sigmoid(1.702 * x)


def silu(x):
    return x * mint.sigmoid(x)


def relu(x):
    return mint.relu(x)


def selu(x):
    return mint.selu(x)


def tanh(x):
    return mint.tanh(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu,
    "quick_gelu": quick_gelu,
    "tanh": tanh,
}


# ---------- Utils ----------
def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


class initialization:
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        tensor.set_data(mindspore.Tensor(np.random.normal(mean, std, tensor.shape).astype(np.float32)))
        return tensor

    @staticmethod
    def zeros_(tensor):
        tensor.set_data(mindspore.Tensor(np.zeros(tensor.shape, dtype=np.float32)))
        return tensor

    @staticmethod
    def ones_(tensor):
        tensor.set_data(mindspore.Tensor(np.ones(tensor.shape, dtype=np.float32)))
        return tensor

    @staticmethod
    def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
        # Simple truncated normal approximation
        data = np.random.normal(mean, std, tensor.shape)
        data = np.clip(data, a, b)
        tensor.set_data(mindspore.Tensor(data.astype(np.float32)))
        return tensor

    @staticmethod
    def copy_(tensor, other):
        tensor.set_data(mindspore.Tensor(other.asnumpy()))


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None
    base_model_prefix = ""
    supports_gradient_checkpointing = False

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        params = list(self.get_parameters())
        if params:
            return params[0].dtype
        return mindspore.float32

    def invert_attention_mask(self, attention_mask):
        if attention_mask.ndim == 2:
            extended = mint.unsqueeze(mint.unsqueeze(attention_mask, 1), 1)
            extended = extended.astype(self.dtype)
        elif attention_mask.ndim == 3:
            extended = mint.unsqueeze(attention_mask, 1)
            extended = extended.astype(self.dtype)
        else:
            extended = attention_mask.astype(self.dtype)
        return (1.0 - extended) * -10000.0

    def get_extended_attention_mask(self, attention_mask, input_shape):
        return self.invert_attention_mask(attention_mask)

    def post_init(self, *args, **kwargs):
        pass

    def _init_weights(self, module):
        """Initialize the weights."""
        pass

    def warn_if_padding_and_no_attention_mask(self, input_ids, attention_mask):
        pass


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    """Chunk forward along chunk_dim if chunk_size > 0."""
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    chunks = mint.split(tensor, split_size_or_sections=chunk_size, axis=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return mint.cat(outputs, axis=dim)


class _Logger:
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def error(self, *a, **k): pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()
