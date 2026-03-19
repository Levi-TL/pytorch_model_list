# Copyright 2022 ConvNeXT model - decoupled MindSpore version (simplified)
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithNoAttention, BaseModelOutputWithPoolingAndNoAttention,
    logging, gelu
)
from configuration_convnext import ConvNextConfig

logger = logging.get_logger(__name__)

class ConvNextEmbeddings(nn.Cell):
    """Patch embeddings for ConvNeXT"""
    def __init__(self, config):
        super().__init__()
        self.patch_embeddings = nn.Conv2d(
            config.num_channels, config.hidden_sizes[0], 
            kernel_size=config.patch_size, stride=config.patch_size,
            pad_mode='valid'
        )
        self.num_channels = config.num_channels

    def construct(self, pixel_values: Tensor) -> Tensor:
        embeddings = self.patch_embeddings(pixel_values)
        return embeddings

class ConvNextLayer(nn.Cell):
    """ConvNeXT block: depthwise conv + LayerNorm + pointwise conv + GELU + pointwise conv."""
    def __init__(self, config, dim, drop_path=0.0):
        super().__init__()
        # Depthwise conv - group = channels for depthwise separable
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, pad_mode='pad', padding=3, group=dim)
        self.layernorm = nn.LayerNorm((dim,), epsilon=1e-6)
        # Pointwise convs (1x1 convs implemented as linear layers after permute)
        self.pwconv1 = nn.Dense(dim, 4 * dim)
        self.act = gelu
        self.pwconv2 = nn.Dense(4 * dim, dim)
        # Layer scale (simplified, no actual scaling in this version)
        self.use_layer_scale = config.layer_scale_init_value > 0

    def construct(self, features: Tensor) -> Tensor:
        residual = features
        
        # Depthwise conv
        features = self.dwconv(features)
        
        # Permute to (N, H, W, C) for LayerNorm and Linear
        features = features.transpose(0, 2, 3, 1)
        features = self.layernorm(features)
        
        # Pointwise convs
        features = self.pwconv1(features)
        features = self.act(features)
        features = self.pwconv2(features)
        
        # Permute back to (N, C, H, W)
        features = features.transpose(0, 3, 1, 2)
        
        # Residual connection
        features = residual + features
        return features

class ConvNextStage(nn.Cell):
    """A stage in ConvNeXT with optional downsampling and multiple blocks."""
    def __init__(self, config, in_channels, out_channels, depth, drop_path_rates):
        super().__init__()
        # Downsampling (except first stage)
        if in_channels != out_channels:
            self.downsampling_layer = nn.SequentialCell([
                nn.Conv2d(in_channels, out_channels, kernel_size=2, stride=2, pad_mode='valid'),
            ])
        else:
            self.downsampling_layer = None
        
        # ConvNeXT blocks
        self.layers = nn.CellList([
            ConvNextLayer(config, out_channels, drop_path=drop_path_rates[j])
            for j in range(depth)
        ])

    def construct(self, hidden_states: Tensor) -> Tensor:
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
        self.stages = nn.CellList()
        for i in range(config.num_stages):
            in_channels = config.hidden_sizes[i-1] if i > 0 else config.hidden_sizes[0]
            out_channels = config.hidden_sizes[i]
            depth = config.depths[i]
            stage_drop_paths = [0.0] * depth  # Simplified drop path
            
            self.stages.append(ConvNextStage(config, in_channels, out_channels, depth, stage_drop_paths))
        
        self.post_init()
        self.mean = ops.ReduceMean(keep_dims=False)

    def post_init(self):
        pass

    def construct(self, pixel_values, output_hidden_states=False):
        hidden_states = self.embeddings(pixel_values)
        
        all_hidden_states = [] if output_hidden_states else None
        
        for stage in self.stages:
            hidden_states = stage(hidden_states)
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
        
        # Global average pooling
        pooled_output = self.mean(hidden_states, (2, 3))  # (N, C, H, W) -> (N, C)
        
        return BaseModelOutputWithPoolingAndNoAttention(
            last_hidden_state=hidden_states,
            pooler_output=pooled_output,
            hidden_states=all_hidden_states
        )

__all__ = [
    "ConvNextConfig",
    "ConvNextModel",
]
