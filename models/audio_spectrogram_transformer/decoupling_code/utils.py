# Copyright 2022 MIT and The HuggingFace Inc. team.
# AST 解耦用工具：纯 PyTorch，不依赖 transformers。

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
        self.num_labels = kwargs.pop("num_labels", 2)
        self.problem_type = kwargs.pop("problem_type", None)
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
    pass


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class SequenceClassifierOutput(ModelOutput):
    pass


# ---------- Attention / Layers ----------
class Unpack:
    pass


class TransformersKwargs:
    pass


class GradientCheckpointingLayer(torch.nn.Module):
    """Pass-through base for gradient checkpointing; decoupled impl does not use it."""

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


def _sequence_classification_loss(labels, logits, config, **kwargs):
    """Compute loss for sequence/image/audio classification (regression, single-label, multi-label)."""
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


class PreTrainedModel(torch.nn.Module):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def loss_function(self, labels, logits, config=None, **kwargs):
        config = config or self.config
        return _sequence_classification_loss(labels, logits, config, **kwargs)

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
