# Copyright 2023 EfficientNet model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithNoAttention,
    logging, silu
)
from configuration_efficientnet import EfficientNetConfig

logger = logging.get_logger(__name__)

class EfficientNetConv2d(nn.Module):
    """Conv2d with batch norm and activation."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, bias=False):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.99)
        self.act = silu

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

class EfficientNetEmbeddings(nn.Module):
    """EfficientNet stem: conv + bn + act"""
    def __init__(self, config):
        super().__init__()
        self.conv_stem = EfficientNetConv2d(
            config.num_channels, 
            config.in_channels[0], 
            kernel_size=3, 
            stride=2, 
            padding=1
        )

    def forward(self, pixel_values):
        return self.conv_stem(pixel_values)

class EfficientNetBlock(nn.Module):
    """Simplified EfficientNet block (MBConv-like)."""
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, expand_ratio=1):
        super().__init__()
        self.use_residual = stride == 1 and in_channels == out_channels
        hidden_dim = in_channels * expand_ratio
        
        layers = []
        # Expansion
        if expand_ratio != 1:
            layers.append(EfficientNetConv2d(in_channels, hidden_dim, 1))
        
        # Depthwise
        padding = kernel_size // 2
        layers.append(nn.Conv2d(hidden_dim, hidden_dim, kernel_size, stride=stride, 
                                  padding=padding, groups=hidden_dim, bias=False))
        layers.append(nn.BatchNorm2d(hidden_dim, eps=1e-3, momentum=0.99))
        layers.append(nn.SiLU())
        
        # Projection
        layers.append(nn.Conv2d(hidden_dim, out_channels, 1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.99))
        
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_residual:
            return x + self.block(x)
        else:
            return self.block(x)

class EfficientNetEncoder(nn.Module):
    """EfficientNet encoder with MBConv blocks."""
    def __init__(self, config):
        super().__init__()
        self.config = config
        
        # Build stages
        self.blocks = nn.ModuleList()
        in_channels = config.in_channels[0]
        
        for i, (out_channels, kernel_size, stride, num_repeat, expand_ratio) in enumerate(
            zip(config.out_channels, config.kernel_sizes, config.strides, 
                config.num_block_repeats, config.expand_ratios)
        ):
            # First block with stride
            self.blocks.append(
                EfficientNetBlock(in_channels, out_channels, kernel_size, stride, expand_ratio)
            )
            
            # Remaining blocks with stride 1
            for _ in range(num_repeat - 1):
                self.blocks.append(
                    EfficientNetBlock(out_channels, out_channels, kernel_size, 1, expand_ratio)
                )
            
            in_channels = out_channels

    def forward(self, hidden_states, output_hidden_states=False):
        all_hidden_states = [] if output_hidden_states else None
        
        for block in self.blocks:
            hidden_states = block(hidden_states)
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
        
        return hidden_states, all_hidden_states

class EfficientNetModel(PreTrainedModel):
    """EfficientNet base model"""
    config_class = EfficientNetConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        # Embeddings (stem)
        self.embeddings = EfficientNetEmbeddings(config)
        
        # Encoder
        self.encoder = EfficientNetEncoder(config)
        
        # Final conv
        self.conv_head = EfficientNetConv2d(
            config.out_channels[-1], 
            config.hidden_dim, 
            1
        )
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.BatchNorm2d):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()

    def forward(self, pixel_values, output_hidden_states=False):
        hidden_states = self.embeddings(pixel_values)
        hidden_states, all_hidden_states = self.encoder(
            hidden_states, 
            output_hidden_states=output_hidden_states
        )
        hidden_states = self.conv_head(hidden_states)
        
        return BaseModelOutputWithNoAttention(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states
        )

__all__ = [
    "EfficientNetConfig",
    "EfficientNetModel",
]
