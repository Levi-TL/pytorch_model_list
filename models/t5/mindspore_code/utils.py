# Copyright 2020 T5 decoupled utils - MindSpore version
import os
import json
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
from mindspore import mint
from typing import Optional, Union, Tuple

class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        if os.path.isdir(pretrained_model_name_or_path):
            config_path = os.path.join(pretrained_model_name_or_path, "config.json")
        else:
            config_path = pretrained_model_name_or_path
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        config_dict.update(kwargs)
        return cls(**config_dict)

class PreTrainedModel(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config

class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

class Seq2SeqModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, decoder_hidden_states=None, 
                 decoder_attentions=None, cross_attentions=None, encoder_last_hidden_state=None,
                 encoder_hidden_states=None, encoder_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.decoder_hidden_states = decoder_hidden_states
        self.decoder_attentions = decoder_attentions
        self.cross_attentions = cross_attentions
        self.encoder_last_hidden_state = encoder_last_hidden_state
        self.encoder_hidden_states = encoder_hidden_states
        self.encoder_attentions = encoder_attentions

class logging:
    @staticmethod
    def get_logger(name):
        class DummyLogger:
            def info(self, msg): pass
        return DummyLogger()
