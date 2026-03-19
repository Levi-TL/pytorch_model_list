# Copyright 2023 Bros decoupled utils
import os
import json
import torch
import torch.nn as nn
from typing import Optional, Union

class PreTrainedConfig:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(self.__dict__, f, indent=2)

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

class PreTrainedModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values

class logging:
    @staticmethod
    def get_logger(name):
        class Dummy:
            def info(self, msg): pass
        return Dummy()
