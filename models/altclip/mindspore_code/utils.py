# AltCLIP MindSpore 工具：使用 mint，无 torch。

import os
import json
import numpy as np
from typing import Optional, Union, Dict, Any, List

from mindspore import nn, mint
import mindspore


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

    def to_dict(self):
        d = self.__dict__.copy()
        d.pop("kwargs", None)
        return d

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(self.to_dict(), f, indent=2)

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
    pass


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPoolingAndProjection(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class Unpack:
    pass


class TransformersKwargs:
    pass


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


def gelu(x):
    coeff = float((2.0 / 3.141592653589793) ** 0.5)
    inner = x + float(0.044715) * mint.pow(x, 3.0)
    return float(0.5) * x * (float(1.0) + mint.tanh(inner * coeff))


def quick_gelu(x):
    return x * mint.sigmoid(float(1.702) * x)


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


def eager_attention_forward(
    module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs
):
    attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights.astype(mindspore.float32), dim=-1).astype(query.dtype)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout, training=getattr(module, "training", False))
    attn_output = mint.matmul(attn_weights, value)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}

    def get_interface(self, impl_name, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def can_return_tuple(f):
    return f


def torch_int(x):
    return int(x)


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    size = tensor.shape[dim]
    outputs = []
    for start in range(0, size, chunk_size):
        end = min(start + chunk_size, size)
        if dim == 0:
            chunk = tensor[start:end]
        elif dim == 1:
            chunk = tensor[:, start:end]
        elif dim == 2:
            chunk = tensor[:, :, start:end]
        else:
            chunk = tensor
        out_chunk = forward_fn(chunk, *input_tensors[1:])
        outputs.append(out_chunk)
    return mint.cat(outputs, dim=dim)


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
        if hasattr(tensor, "set_data"):
            if hasattr(src, "asnumpy"):
                arr = src.asnumpy()
            else:
                arr = np.array(src)
            tensor.set_data(mindspore.Tensor(arr, tensor.dtype))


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

    def get_extended_attention_mask(self, attention_mask, input_shape, dtype=None, device=None):
        if dtype is None:
            dtype = self.dtype
        if attention_mask.ndim == 3:
            extended = attention_mask.reshape(
                attention_mask.shape[0], 1, attention_mask.shape[1], attention_mask.shape[2]
            ).astype(dtype)
        elif attention_mask.ndim == 2:
            extended = attention_mask.reshape(
                attention_mask.shape[0], 1, 1, attention_mask.shape[1]
            ).astype(dtype)
        else:
            raise ValueError(f"Wrong shape for attention_mask (shape {attention_mask.shape})")
        finfo = np.finfo(np.float32) if dtype == mindspore.float32 else np.finfo(np.float16)
        min_val = float(finfo.min)
        extended = (1.0 - extended) * min_val
        return extended

    def warn_if_padding_and_no_attention_mask(self, input_ids, attention_mask):
        pass

    def post_init(self, *args, **kwargs):
        if hasattr(self, "_init_weights") and callable(getattr(self, "_init_weights")):
            for _, cell in self.cells_and_names():
                self._init_weights(cell)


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
