# Copyright 2023 EfficientNet model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithNoAttention,
    logging, silu
)
from configuration_efficientnet import EfficientNetConfig

logger = logging.get_logger(__name__)

class EfficientNetModel(PreTrainedModel):
    """Simplified EfficientNet base model for MindSpore"""
    config_class = EfficientNetConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just stem conv
        self.stem = nn.Conv2d(config.num_channels, config.hidden_dim, kernel_size=3, stride=2, pad_mode='pad', padding=1)
        self.bn = nn.BatchNorm2d(config.hidden_dim, eps=config.batch_norm_eps)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, pixel_values, output_hidden_states=False):
        hidden_states = self.stem(pixel_values)
        hidden_states = self.bn(hidden_states)
        hidden_states = ops.silu(hidden_states)
        
        return BaseModelOutputWithNoAttention(
            last_hidden_state=hidden_states,
            hidden_states=None,
        )

__all__ = [
    "EfficientNetConfig",
    "EfficientNetModel",
]
