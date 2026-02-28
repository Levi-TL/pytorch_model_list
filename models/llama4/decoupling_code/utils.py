# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
# 解耦用工具：纯 PyTorch，不依赖 transformers。

import os
import json
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List


class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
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


class RopeParameters:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __getitem__(self, key):
        return getattr(self, key)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def to_dict(self):
        return self.__dict__.copy()


class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutput(ModelOutput):
    pass


class CausalLMOutputWithPast(ModelOutput):
    pass


class BaseModelOutputWithPooling(ModelOutput):
    pass


class Cache:
    def __init__(self):
        self.key_cache = []
        self.value_cache = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        return key_states, value_states

    def get_seq_length(self):
        if not self.key_cache:
            return 0
        return self.key_cache[0].shape[-2]


class DynamicCache(Cache):
    def __init__(self, config=None):
        super().__init__()


class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()


class Unpack:
    pass


class TransformersKwargs:
    pass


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


def eager_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    scaling: float = 1.0,
    dropout: float = 0.0,
    **kwargs,
):
    query = query * scaling
    attn_weights = torch.matmul(query, key.transpose(-2, -1))
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}

    def get_interface(self, impl_name: str, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()
ALL_ATTENTION_FUNCTIONS._impls["eager"] = eager_attention_forward


def maybe_autocast(device_type="cpu", enabled=True):
    return torch.cuda.amp.autocast(enabled=enabled) if device_type == "cuda" else torch.no_grad()


def auto_docstring(func=None, **kwargs):
    """占位：接受 custom_intro 等关键字参数，不做处理。"""
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def create_causal_mask(**kwargs):
    input_embeds = kwargs.get("input_embeds", None)
    if input_embeds is None:
        return None
    batch_size, seq_len, _ = input_embeds.shape
    causal_mask = torch.tril(torch.full((seq_len, seq_len), -float("inf")), diagonal=-1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    return causal_mask


def create_chunked_causal_mask(**kwargs):
    """解耦：与 create_causal_mask 同义，用于 chunked attention 路径。"""
    return create_causal_mask(**kwargs)


def compute_default_rope_parameters(config, device=None, seq_len=None):
    base = config.rope_parameters["rope_theta"]
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    attention_factor = 1.0
    inv_freq = 1.0 / (
        base ** (torch.arange(0, dim, 2, dtype=torch.int64).to(device=device, dtype=torch.float) / dim)
    )
    return inv_freq, attention_factor


ROPE_INIT_FUNCTIONS = {"default": compute_default_rope_parameters}


def dynamic_rope_update(func):
    return func


class PreTrainedModel(torch.nn.Module):
    """解耦用基类，仅保留 config 与子模块注册。"""

    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    def post_init(self, *args, **kwargs):
        pass


# 占位：logging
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


def can_return_tuple(f):
    return f


def merge_with_config_defaults(f):
    return f


def capture_outputs(tie_last_hidden_states=True):
    """占位：支持 @capture_outputs 与 @capture_outputs(...)，保证被装饰函数被正确替换并转发调用。"""

    def dec(f):
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper

    # @capture_outputs 无括号时：唯一参数是被装饰函数，应直接返回
    if callable(tie_last_hidden_states):
        return tie_last_hidden_states
    return dec


def torch_compilable_check(*args, **kwargs):
    pass


def use_kernel_forward_from_hub(name):
    def dec(f):
        return f
    return dec


# 供 modeling 中 init.normal_ 等使用
class initialization:
    normal_ = staticmethod(torch.nn.init.normal_)
    zeros_ = staticmethod(torch.nn.init.zeros_)
    ones_ = staticmethod(torch.nn.init.ones_)


init = initialization


class GenerationMixin:
    """占位：解耦环境下不实现 .generate()，仅保证继承不报错。"""
    pass
