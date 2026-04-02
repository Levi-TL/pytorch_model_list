# Copyright 2021 CLIP decoupled utils - MindSpore version
import os
import json
import mindspore
from mindspore import nn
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

class PreTrainedModel(nn.Cell):
    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config

    def post_init(self):
        pass

class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

class CLIPOutput(ModelOutput):
    def __init__(self, loss=None, logits_per_image=None, logits_per_text=None, 
                 text_embeds=None, image_embeds=None, text_model_output=None, vision_model_output=None):
        self.loss = loss
        self.logits_per_image = logits_per_image
        self.logits_per_text = logits_per_text
        self.text_embeds = text_embeds
        self.image_embeds = image_embeds
        self.text_model_output = text_model_output
        self.vision_model_output = vision_model_output

class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions

class CLIPModelOutput(ModelOutput):
    def __init__(self, loss=None, logits_per_image=None, logits_per_text=None, text_embeds=None, image_embeds=None):
        self.loss = loss
        self.logits_per_image = logits_per_image
        self.logits_per_text = logits_per_text
        self.text_embeds = text_embeds
        self.image_embeds = image_embeds

class logging:
    @staticmethod
    def get_logger(name):
        class DummyLogger:
            def info(self, msg): pass
            def warning(self, msg): pass
            def error(self, msg): pass
        return DummyLogger()

def quick_gelu(x):
    return x * mint.sigmoid(1.702 * x)

def gelu(x):
    return mint.nn.functional.gelu(x)
