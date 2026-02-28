# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
# MindSpore 侧工具：配置与输出结构，无框架张量依赖，供 configuration / modeling 使用。

import os
import json
from typing import Union

# 配置与输出为纯 Python 结构，与 decoupling_code/utils 对齐，便于双端一致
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
