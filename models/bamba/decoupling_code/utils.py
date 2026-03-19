# Copyright 2024 Bamba decoupled utils
# PyTorch only, no transformers dependencies

import os
import json
import torch
import torch.nn as nn
from typing import Optional, Union, Dict, Any, List, Tuple

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    """Base config class for decoupled models"""
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.num_labels = kwargs.pop("num_labels", 2)
        self.problem_type = kwargs.pop("problem_type", None)
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        config_dict = {k: v for k, v in self.__dict__.items() if k != "kwargs"}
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


class PreTrainedModel(nn.Module):
    """Base model class for decoupled models"""
    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(save_directory, "pytorch_model.bin"))
        self.config.save_pretrained(save_directory)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs):
        config = cls.config_class.from_pretrained(pretrained_model_name_or_path, **kwargs)
        model = cls(config)
        if os.path.isdir(pretrained_model_name_or_path):
            model_path = os.path.join(pretrained_model_name_or_path, "pytorch_model.bin")
        else:
            model_path = pretrained_model_name_or_path
        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state_dict)
        return model


# ---------- Model Outputs ----------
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
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class CausalLMOutputWithPast(ModelOutput):
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


# ---------- Logging ----------
class DummyLogger:
    def warning_once(self, msg): pass
    def warning(self, msg): pass
    def info(self, msg): pass
    def debug(self, msg): pass


class logging:
    @staticmethod
    def get_logger(name):
        return DummyLogger()


# ---------- Activations ----------
class ACT2FN:
    @staticmethod
    def gelu(x):
        return torch.nn.functional.gelu(x)

    @staticmethod
    def relu(x):
        return torch.nn.functional.relu(x)

    @staticmethod
    def silu(x):
        return torch.nn.functional.silu(x)

    @staticmethod
    def gelu_new(x):
        return torch.nn.functional.gelu(x)

    @classmethod
    def get(cls, name):
        return getattr(cls, name, cls.gelu)


# ---------- Cache Utils ----------
class Cache:
    """Base cache class"""
    def __init__(self):
        self._seen_tokens = 0


# ---------- Generation Mixin ----------
class GenerationMixin:
    """Minimal generation mixin for decoupled models"""
    def generate(self, input_ids, max_new_tokens=20, **kwargs):
        """Simple greedy generation"""
        for _ in range(max_new_tokens):
            outputs = self(input_ids, **kwargs)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs[0]
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids


# ---------- Layer Base ----------
class GradientCheckpointingLayer(nn.Module):
    """Base layer with gradient checkpointing support"""
    def __init__(self):
        super().__init__()
        self._gradient_checkpointing_func = None

    def _set_gradient_checkpointing(self, func):
        self._gradient_checkpointing_func = func
