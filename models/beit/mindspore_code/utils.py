# BEiT MindSpore 工具：无 torch，使用 mint。

import os
import json
import numpy as np
from functools import lru_cache
from typing import Optional, Union, Dict, Any, List

from mindspore import nn, mint

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.chunk_size_feed_forward = kwargs.pop("chunk_size_feed_forward", 0)
        self.num_labels = kwargs.pop("num_labels", 2)
        self.problem_type = kwargs.pop("problem_type", None)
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


# ---------- BackboneConfigMixin ----------
class BackboneConfigMixin:
    def set_output_features_output_indices(self, out_features, out_indices):
        self._out_features = out_features
        self._out_indices = list(out_indices) if isinstance(out_indices, tuple) else out_indices
        self.verify_out_features_out_indices()
        of, oi = self._out_features, self._out_indices
        if oi is None and of is None:
            oi = [len(self.stage_names) - 1]
            of = [self.stage_names[-1]]
        elif oi is None and of is not None:
            oi = [self.stage_names.index(layer) for layer in of]
        elif of is None and oi is not None:
            of = [self.stage_names[idx] for idx in oi]
        self._out_features, self._out_indices = of, oi
        self.verify_out_features_out_indices()

    def verify_out_features_out_indices(self):
        if self.stage_names is None:
            raise ValueError("stage_names must be set")
        if self._out_features is not None:
            if any(f not in self.stage_names for f in self._out_features):
                raise ValueError(f"out_features must be subset of stage_names: {self.stage_names}")
        if self._out_indices is not None:
            pos = [i % len(self.stage_names) if i < 0 else i for i in self._out_indices]
            if any(i not in range(len(self.stage_names)) for i in pos):
                raise ValueError(f"out_indices invalid for stage_names: {self.stage_names}")

    @property
    def out_features(self):
        return self._out_features

    @out_features.setter
    def out_features(self, v):
        self.set_output_features_output_indices(out_features=v, out_indices=None)

    @property
    def out_indices(self):
        return self._out_indices

    @out_indices.setter
    def out_indices(self, v):
        self.set_output_features_output_indices(out_features=None, out_indices=v)


class BackboneMixin:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


# ---------- ModelOutput ----------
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


class BeitModelOutputWithPooling(BaseModelOutputWithPooling):
    pass


class BackboneOutput(ModelOutput):
    pass


class ImageClassifierOutput(ModelOutput):
    pass


class MaskedLMOutput(ModelOutput):
    pass


class SemanticSegmenterOutput(ModelOutput):
    pass


def compile_compatible_method_lru_cache(*lru_args, **lru_kwargs):
    def decorator(func):
        return lru_cache(*lru_args, **lru_kwargs)(func)
    return decorator


def torch_int(x):
    return int(x)


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


# ---------- Activations ----------
def gelu(x):
    coeff = float((2.0 / 3.141592653589793) ** 0.5)
    inner = x + 0.044715 * mint.pow(x, 3.0)
    return 0.5 * x * (1.0 + mint.tanh(coeff * inner))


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


# ---------- Initialization ----------
class initialization:
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        data = mint.randn(tensor.shape) * std + mean
        if hasattr(tensor, "set_data"):
            tensor.set_data(data.astype(tensor.dtype))
        elif hasattr(tensor, "assign_value"):
            tensor.assign_value(data)

    @staticmethod
    def zeros_(tensor):
        data = mint.zeros(tensor.shape, dtype=tensor.dtype)
        if hasattr(tensor, "set_data"):
            tensor.set_data(data)
        elif hasattr(tensor, "assign_value"):
            tensor.assign_value(data)

    @staticmethod
    def ones_(tensor):
        data = mint.ones(tensor.shape, dtype=tensor.dtype)
        if hasattr(tensor, "set_data"):
            tensor.set_data(data)
        elif hasattr(tensor, "assign_value"):
            tensor.assign_value(data)

    @staticmethod
    def constant_(tensor, val):
        data = mint.full(tensor.shape, val, dtype=tensor.dtype)
        if hasattr(tensor, "set_data"):
            tensor.set_data(data)
        elif hasattr(tensor, "assign_value"):
            tensor.assign_value(data)

    @staticmethod
    def trunc_normal_(tensor, mean=0.0, std=1.0):
        initialization.normal_(tensor, mean=mean, std=std)

    @staticmethod
    def copy_(tensor, other):
        if hasattr(tensor, "assign_value"):
            tensor.assign_value(other)
        elif hasattr(tensor, "set_data") and hasattr(other, "astype"):
            tensor.set_data(other.astype(tensor.dtype))


init = initialization


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


def _sequence_classification_loss(labels, logits, config, **kwargs):
    num_labels = config.num_labels
    problem_type = getattr(config, "problem_type", None)
    if problem_type is None:
        if num_labels == 1:
            problem_type = "regression"
        else:
            problem_type = "single_label_classification"
    if problem_type == "regression":
        loss_fct = mint.nn.MSELoss()
        if num_labels == 1:
            return loss_fct(logits.squeeze(), labels.squeeze())
        return loss_fct(logits, labels)
    elif problem_type == "single_label_classification":
        loss_fct = mint.nn.CrossEntropyLoss()
        return loss_fct(logits.view(-1, num_labels), labels.view(-1))
    elif problem_type == "multi_label_classification":
        loss_fct = mint.nn.BCEWithLogitsLoss()
        return loss_fct(logits, labels)
    raise ValueError(f"Unknown problem_type: {problem_type}")


class PreTrainedModel(nn.Cell):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        params = self.get_parameters()
        return next(iter(params)).dtype if params else mint.float32

    def _init_weights(self, module):
        pass

    def loss_function(self, labels, logits, config=None, **kwargs):
        config = config or self.config
        return _sequence_classification_loss(labels, logits, config, **kwargs)

    def post_init(self, *args, **kwargs):
        pass


class _Logger:
    _warned = set()

    def debug(self, *a, **k):
        pass

    def info(self, *a, **k):
        pass

    def warning(self, *a, **k):
        pass

    def warning_once(self, msg):
        if msg not in self._warned:
            self._warned.add(msg)

    def error(self, *a, **k):
        pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()
