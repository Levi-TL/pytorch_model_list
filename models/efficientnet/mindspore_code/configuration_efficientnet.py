# Copyright 2023 EfficientNet configuration - decoupled MindSpore version
from utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class EfficientNetConfig(PreTrainedConfig):
    """Configuration for EfficientNet model"""
    model_type = "efficientnet"
    
    def __init__(
        self,
        num_channels: int = 3,
        image_size: int = 600,
        width_coefficient: float = 2.0,
        depth_coefficient: float = 3.1,
        depth_divisor: int = 8,
        kernel_sizes=None,
        in_channels=None,
        out_channels=None,
        depthwise_padding=None,
        strides=None,
        num_block_repeats=None,
        expand_ratios=None,
        squeeze_expansion_ratio: float = 0.25,
        hidden_act: str = "silu",
        hidden_dim: int = 1280,
        pooling_type: str = "mean",
        initializer_range: float = 0.02,
        batch_norm_eps: float = 1e-3,
        batch_norm_momentum: float = 0.99,
        dropout_rate: float = 0.5,
        drop_connect_rate: float = 0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        self.num_channels = num_channels
        self.image_size = image_size
        self.width_coefficient = width_coefficient
        self.depth_coefficient = depth_coefficient
        self.depth_divisor = depth_divisor
        self.kernel_sizes = kernel_sizes if kernel_sizes is not None else [3, 3, 5, 3, 5, 5, 3]
        self.in_channels = in_channels if in_channels is not None else [32, 16, 24, 40, 80, 112, 192]
        self.out_channels = out_channels if out_channels is not None else [16, 24, 40, 80, 112, 192, 320]
        self.depthwise_padding = depthwise_padding if depthwise_padding is not None else []
        self.strides = strides if strides is not None else [1, 2, 2, 2, 1, 2, 1]
        self.num_block_repeats = num_block_repeats if num_block_repeats is not None else [1, 2, 2, 3, 3, 4, 1]
        self.expand_ratios = expand_ratios if expand_ratios is not None else [1, 6, 6, 6, 6, 6, 6]
        self.squeeze_expansion_ratio = squeeze_expansion_ratio
        self.hidden_act = hidden_act
        self.hidden_dim = hidden_dim
        self.pooling_type = pooling_type
        self.initializer_range = initializer_range
        self.batch_norm_eps = batch_norm_eps
        self.batch_norm_momentum = batch_norm_momentum
        self.dropout_rate = dropout_rate
        self.drop_connect_rate = drop_connect_rate

__all__ = ["EfficientNetConfig"]
