# BLIP-2 MindSpore 侧工具：配置与输出结构（与 decoupling_code 对齐，无框架张量依赖）

import os
import json
from typing import Union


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


class _Logger:
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def error(self, *a, **k): pass


def get_logger(_name):
    return _Logger()


logging = type("Logging", (), {"get_logger": staticmethod(lambda name: get_logger(name))})()


class BaseModelOutput:
    def __init__(self, last_hidden_state=None):
        self.last_hidden_state = last_hidden_state


class BaseModelOutputWithPooling:
    def __init__(self, last_hidden_state=None, pooler_output=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output


class BaseModelOutputWithPoolingAndCrossAttentions:
    def __init__(self, last_hidden_state=None, pooler_output=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.cross_attentions = cross_attentions


class Blip2ForConditionalGenerationModelOutput:
    def __init__(self, loss=None, logits=None, vision_outputs=None, qformer_outputs=None, language_model_outputs=None):
        self.loss = loss
        self.logits = logits
        self.vision_outputs = vision_outputs
        self.qformer_outputs = qformer_outputs
        self.language_model_outputs = language_model_outputs
