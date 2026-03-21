# Copyright 2025 Cohere team. All rights reserved.
# AyaVision MindSpore utils

import os
import json
from typing import Optional, Union, Dict, Any, List

import mindspore
from mindspore import nn, mint


class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", True)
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

    def __getitem__(self, index):
        return self.to_tuple()[index]


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutput(ModelOutput):
    pass


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class Cache:
    """Simple cache placeholder for key-value cache."""
    pass


class TransformersKwargs:
    pass


class Unpack:
    pass


def silu(x):
    return x * mint.sigmoid(x)


# MindSpore activations
ACT2FN = {
    "gelu": lambda x: mint.nn.functional.gelu(x),
    "relu": lambda x: mint.relu(x),
    "silu": silu,
    "selu": lambda x: mint.selu(x),
    "gelu_new": lambda x: mint.nn.functional.gelu(x),
    "quick_gelu": lambda x: x * mint.sigmoid(1.702 * x),
}


class GenerationMixin:
    """Placeholder for generation mixin."""
    pass


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def merge_with_config_defaults(f):
    return f


def can_return_tuple(f):
    return f


def torch_compilable_check(condition, message=""):
    """Placeholder for torch compilable check."""
    if not condition:
        raise ValueError(message)


class initialization:
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        return mint.nn.init.normal_(tensor, mean, std)
    
    @staticmethod
    def zeros_(tensor):
        return mint.nn.init.zeros_(tensor)
    
    @staticmethod
    def ones_(tensor):
        return mint.nn.init.ones_(tensor)


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    def post_init(self, *args, **kwargs):
        pass

    def get_input_embeddings(self):
        raise NotImplementedError

    def set_input_embeddings(self, value):
        raise NotImplementedError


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


# AyaVision specific output classes
class AyaVisionCausalLMOutputWithPast(ModelOutput):
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None, image_hidden_states=None):
        self.loss = loss
        self.logits = logits
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.image_hidden_states = image_hidden_states


class AyaVisionModelOutputWithPast(BaseModelOutputWithPast):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, image_hidden_states=None):
        super().__init__(last_hidden_state, past_key_values, hidden_states, attentions)
        self.image_hidden_states = image_hidden_states
