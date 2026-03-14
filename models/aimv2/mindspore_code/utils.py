# Aimv2 MindSpore 工具：无 torch，使用 mint。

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
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        config_dict = {k: v for k, v in self.__dict__.items() if k != "kwargs" and not k.startswith("_")}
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
    pass


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


def create_causal_mask(
    config,
    inputs_embeds=None,
    position_ids=None,
    attention_mask=None,
    cache_position=None,
    past_key_values=None,
    **kwargs,
):
    """Create causal attention mask for decoder-only text encoder."""
    if attention_mask is None:
        return None
    batch, seq_len = inputs_embeds.shape[0], inputs_embeds.shape[1]
    dtype = inputs_embeds.dtype
    inf_val = mint.full((seq_len, seq_len), float("-inf"), dtype=dtype)
    causal = mint.triu(inf_val, diagonal=1)
    causal = causal.reshape(1, 1, seq_len, seq_len)
    causal = causal + mint.zeros((batch, 1, seq_len, seq_len), dtype=dtype)
    if attention_mask.ndim == 2:
        extended = attention_mask.reshape(batch, 1, 1, seq_len).astype(dtype)
        extended = (1.0 - extended) * -10000.0
        causal = causal + extended
    elif attention_mask.ndim == 4:
        causal = causal + attention_mask
    return causal


def use_kernel_forward_from_hub(*args, **kwargs):
    def identity_dec(cls_or_fn):
        return cls_or_fn
    return identity_dec


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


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
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu,
    "quick_gelu": quick_gelu,
}


def eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    scaling=1.0,
    dropout=0.0,
    **kwargs,
):
    attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights.astype(mindspore.float32), dim=-1).astype(query.dtype)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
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
    def constant_(tensor, value):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.full(tensor.shape, value, dtype=tensor.dtype))

    @staticmethod
    def copy_(tensor, src):
        if hasattr(tensor, "set_data"):
            if hasattr(src, "asnumpy"):
                tensor.set_data(mindspore.Tensor(src.asnumpy(), tensor.dtype))
            else:
                import numpy as np
                arr = np.array(src) if not hasattr(src, "asnumpy") else src.asnumpy()
                tensor.set_data(mindspore.Tensor(arr, tensor.dtype))


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        params = list(self.get_parameters())
        return params[0].dtype if params else mindspore.float32

    def post_init(self, *args, **kwargs):
        if hasattr(self, "_init_weights") and callable(getattr(self, "_init_weights")):
            for _, cell in self.cells_and_names():
                self._init_weights(cell)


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
