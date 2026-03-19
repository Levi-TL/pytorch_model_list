# Copyright 2022 GIT model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling,
    logging
)
from configuration_git import GitVisionConfig, GitConfig

logger = logging.get_logger(__name__)

class GitVisionModel(PreTrainedModel):
    """GIT Vision Model - simplified"""
    config_class = GitVisionConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just patch embeddings
        num_patches = (config.image_size // config.patch_size) ** 2
        self.embeddings = nn.Conv2d(
            config.num_channels, config.hidden_size,
            kernel_size=config.patch_size, stride=config.patch_size
        )
        self.post_init()

    def post_init(self):
        pass

    def construct(self, pixel_values, output_hidden_states=False):
        hidden_states = self.embeddings(pixel_values)
        batch_size = hidden_states.shape[0]
        hidden_states = hidden_states.reshape(batch_size, self.config.hidden_size, -1)
        hidden_states = hidden_states.transpose(0, 2, 1)
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=None,
        )

class GitModel(PreTrainedModel):
    """GIT Model - simplified"""
    config_class = GitConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, pixel_values=None, output_hidden_states=False):
        hidden_states = self.embeddings(input_ids)
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=None,
        )

__all__ = [
    "GitVisionConfig",
    "GitConfig", 
    "GitVisionModel",
    "GitModel",
]
