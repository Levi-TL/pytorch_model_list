# Copyright 2023 CLVP decoupled utils
import os
import json
import math
import torch
import torch.nn as nn
from typing import Optional, Union, Tuple

class PreTrainedConfig:
    """Base config class for decoupled models"""
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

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

class PreTrainedModel(nn.Module):
    """Base model class for decoupled models"""
    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config

class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states

class ClvpOutput(ModelOutput):
    def __init__(self, loss=None, logits_per_text=None, logits_per_speech=None, 
                 text_embeds=None, speech_embeds=None):
        self.loss = loss
        self.logits_per_text = logits_per_text
        self.logits_per_speech = logits_per_speech
        self.text_embeds = text_embeds
        self.speech_embeds = speech_embeds

class logging:
    @staticmethod
    def get_logger(name):
        class DummyLogger:
            def info(self, msg): pass
        return DummyLogger()

def gelu(x):
    """GELU activation"""
    return torch.nn.functional.gelu(x)

def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    """Applies Rotary Position Embedding to the query and key tensors."""
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
