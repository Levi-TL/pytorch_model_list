# Copyright 2021 Blenderbot MindSpore utils
import os
import json
import mindspore
from mindspore import nn, mint

class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(self.__dict__, f, indent=2)

class PreTrainedModel(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config

class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

class Seq2SeqLMOutput(ModelOutput):
    def __init__(self, loss=None, logits=None):
        self.loss = loss
        self.logits = logits
