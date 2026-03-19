# Copyright 2022 GIT model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling,
    logging, quick_gelu
)
from configuration_git import GitVisionConfig, GitConfig

logger = logging.get_logger(__name__)

class GitVisionEmbeddings(nn.Module):
    """Vision embeddings: patch embeddings for images"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        
        self.patch_embedding = nn.Conv2d(
            config.num_channels, self.embed_dim, 
            kernel_size=self.patch_size, stride=self.patch_size
        )
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.position_embedding = nn.Embedding(self.num_patches, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_patches).expand((1, -1)))

    def forward(self, pixel_values):
        batch_size = pixel_values.shape[0]
        patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        
        embeddings = patch_embeds + self.position_embedding(self.position_ids)
        return embeddings

class GitVisionModel(PreTrainedModel):
    """GIT Vision Model (simplified)"""
    config_class = GitVisionConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = GitVisionEmbeddings(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)

    def forward(self, pixel_values, output_hidden_states=False):
        hidden_states = self.embeddings(pixel_values)
        hidden_states = self.post_layernorm(hidden_states)
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=None,
        )

class GitModel(PreTrainedModel):
    """GIT Model (simplified text + vision)"""
    config_class = GitConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)

    def forward(self, input_ids, pixel_values=None, output_hidden_states=False):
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
