# Copyright 2022 ConvNeXT model - decoupled PyTorch version (simplified)
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithNoAttention, BaseModelOutputWithPoolingAndNoAttention,
    logging, gelu
)
from configuration_convnext import ConvNextConfig

logger = logging.get_logger(__name__)

def drop_path(input: torch.Tensor, drop_prob: float = 0.0, training: bool = False) -> torch.Tensor:
    """Drop paths (Stochastic Depth) per sample."""
    if drop_prob == 0.0 or not training:
        return input
    keep_prob = 1 - drop_prob
    shape = (input.shape[0],) + (1,) * (input.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=input.dtype, device=input.device)
    random_tensor.floor_()
    output = input.div(keep_prob) * random_tensor
    return output

class ConvNextDropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return drop_path(hidden_states, self.drop_prob, self.training)

class ConvNextLayerNorm(nn.Module):
    """LayerNorm that supports two data formats: channels_last (default) or channels_first."""
    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.data_format = data_format
        if data_format == "channels_first":
            self.layernorm = nn.LayerNorm(normalized_shape, eps=eps)
        else:
            self.layernorm = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if self.data_format == "channels_first":
            features = features.permute(0, 2, 3, 1)
            features = self.layernorm(features)
            features = features.permute(0, 3, 1, 2)
        else:
            features = self.layernorm(features)
        return features

class ConvNextEmbeddings(nn.Module):
    """Patch embeddings for ConvNeXT"""
    def __init__(self, config):
        super().__init__()
        self.patch_embeddings = nn.Conv2d(
            config.num_channels, config.hidden_sizes[0], 
            kernel_size=config.patch_size, stride=config.patch_size
        )
        self.layernorm = ConvNextLayerNorm(config.hidden_sizes[0], eps=1e-6, data_format="channels_first")
        self.num_channels = config.num_channels

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        embeddings = self.patch_embeddings(pixel_values)
        embeddings = self.layernorm(embeddings)
        return embeddings

class ConvNextLayer(nn.Module):
    """ConvNeXT block: depthwise conv + LayerNorm + pointwise conv + GELU + pointwise conv + Layer Scale."""
    def __init__(self, config, dim, drop_path=0.0):
        super().__init__()
        # Depthwise conv
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.layernorm = ConvNextLayerNorm(dim, eps=1e-6)
        # Pointwise convs (1x1 convs implemented as linear layers)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = gelu
        self.pwconv2 = nn.Linear(4 * dim, dim)
        # Layer scale
        self.layer_scale_parameter = (
            nn.Parameter(config.layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if config.layer_scale_init_value > 0
            else None
        )
        self.drop_path = ConvNextDropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        residual = features
        
        # Depthwise conv
        features = self.dwconv(features)
        
        # Permute to (N, H, W, C) for LayerNorm
        features = features.permute(0, 2, 3, 1)
        features = self.layernorm(features)
        
        # Pointwise convs
        features = self.pwconv1(features)
        features = self.act(features)
        features = self.pwconv2(features)
        
        # Layer scale
        if self.layer_scale_parameter is not None:
            features = self.layer_scale_parameter * features
        
        # Permute back to (N, C, H, W)
        features = features.permute(0, 3, 1, 2)
        
        # Residual connection with drop path
        features = residual + self.drop_path(features)
        return features

class ConvNextStage(nn.Module):
    """A stage in ConvNeXT with optional downsampling and multiple blocks."""
    def __init__(self, config, in_channels, out_channels, depth, drop_path_rates):
        super().__init__()
        # Downsampling (except first stage)
        if in_channels != out_channels:
            self.downsampling_layer = nn.Sequential(
                ConvNextLayerNorm(in_channels, eps=1e-6, data_format="channels_first"),
                nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2),
            )
        else:
            self.downsampling_layer = None
        
        # ConvNeXT blocks
        self.layers = nn.ModuleList([
            ConvNextLayer(config, out_channels, drop_path=drop_path_rates[j])
            for j in range(depth)
        ])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.downsampling_layer is not None:
            hidden_states = self.downsampling_layer(hidden_states)
        
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        
        return hidden_states

class ConvNextModel(PreTrainedModel):
    """ConvNeXT base model"""
    config_class = ConvNextConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        # Embeddings (patchify)
        self.embeddings = ConvNextEmbeddings(config)
        
        # Stages
        drop_path_rates = [x.item() for x in torch.linspace(0, config.drop_path_rate, sum(config.depths))]
        
        self.stages = nn.ModuleList()
        for i in range(config.num_stages):
            in_channels = config.hidden_sizes[i-1] if i > 0 else config.hidden_sizes[0]
            out_channels = config.hidden_sizes[i]
            depth = config.depths[i]
            stage_drop_paths = drop_path_rates[sum(config.depths[:i]):sum(config.depths[:i+1])]
            
            self.stages.append(ConvNextStage(config, in_channels, out_channels, depth, stage_drop_paths))
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def forward(self, pixel_values, output_hidden_states=False):
        hidden_states = self.embeddings(pixel_values)
        
        all_hidden_states = [] if output_hidden_states else None
        
        for stage in self.stages:
            hidden_states = stage(hidden_states)
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
        
        # Global average pooling
        pooled_output = hidden_states.mean(dim=[-2, -1])  # (N, C, H, W) -> (N, C)
        
        return BaseModelOutputWithPoolingAndNoAttention(
            last_hidden_state=hidden_states,
            pooler_output=pooled_output,
            hidden_states=all_hidden_states
        )

__all__ = [
    "ConvNextConfig",
    "ConvNextModel",
]
