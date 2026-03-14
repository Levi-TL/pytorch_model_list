# BEiT 解耦用工具：纯 PyTorch，不依赖 transformers。

import os
import json
import torch
import numpy as np
from functools import lru_cache
from typing import Optional, Union, Dict, Any, List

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
    """Mixin for backbone configs: out_features, out_indices, stage_names."""

    def set_output_features_output_indices(
        self,
        out_features: list | None,
        out_indices: list | None,
    ):
        self._out_features = out_features
        self._out_indices = list(out_indices) if isinstance(out_indices, tuple) else out_indices
        self.verify_out_features_out_indices()
        out_features, out_indices = self._out_features, self._out_indices
        if out_indices is None and out_features is None:
            out_indices = [len(self.stage_names) - 1]
            out_features = [self.stage_names[-1]]
        elif out_indices is None and out_features is not None:
            out_indices = [self.stage_names.index(layer) for layer in out_features]
        elif out_features is None and out_indices is not None:
            out_features = [self.stage_names[idx] for idx in out_indices]
        self._out_features, self._out_indices = out_features, out_indices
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


# ---------- BackboneMixin (stub) ----------
class BackboneMixin:
    """Stub: backbone init is done by derived class."""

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


# ---------- compile_compatible_method_lru_cache (stub) ----------
def compile_compatible_method_lru_cache(*lru_args, **lru_kwargs):
    """Stub: use standard lru_cache for decoupled code."""
    def decorator(func):
        return lru_cache(*lru_args, **lru_kwargs)(func)
    return decorator


# ---------- Utils ----------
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


# ---------- Initialization ----------
class initialization:
    normal_ = staticmethod(torch.nn.init.normal_)
    zeros_ = staticmethod(torch.nn.init.zeros_)
    ones_ = staticmethod(torch.nn.init.ones_)
    constant_ = staticmethod(torch.nn.init.constant_)
    trunc_normal_ = staticmethod(torch.nn.init.trunc_normal_)

    @staticmethod
    def copy_(tensor, other):
        with torch.no_grad():
            tensor.copy_(other)


init = initialization


# ---------- Attention / Layers ----------
class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()


# ---------- Sequence classification loss ----------
def _sequence_classification_loss(labels, logits, config, **kwargs):
    num_labels = config.num_labels
    problem_type = getattr(config, "problem_type", None)
    if problem_type is None:
        if num_labels == 1:
            problem_type = "regression"
        elif num_labels > 1 and (labels.dtype == torch.long or labels.dtype == torch.int):
            problem_type = "single_label_classification"
        else:
            problem_type = "multi_label_classification"
    if problem_type == "regression":
        loss_fct = torch.nn.MSELoss()
        if num_labels == 1:
            return loss_fct(logits.squeeze(), labels.squeeze())
        return loss_fct(logits, labels)
    elif problem_type == "single_label_classification":
        loss_fct = torch.nn.CrossEntropyLoss()
        return loss_fct(logits.view(-1, num_labels), labels.view(-1))
    elif problem_type == "multi_label_classification":
        loss_fct = torch.nn.BCEWithLogitsLoss()
        return loss_fct(logits, labels)
    raise ValueError(f"Unknown problem_type: {problem_type}")


# ---------- PreTrainedModel ----------
class PreTrainedModel(torch.nn.Module):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def _init_weights(self, module):
        """Override in subclass for custom init. Base impl is no-op."""
        pass

    def loss_function(self, labels, logits, config=None, **kwargs):
        config = config or self.config
        return _sequence_classification_loss(labels, logits, config, **kwargs)

    def post_init(self, *args, **kwargs):
        pass


# ---------- Logging ----------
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
