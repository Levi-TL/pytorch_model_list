# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# ALIGN MindSpore configuration (same structure as decoupling)

from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class AlignTextConfig(PreTrainedConfig):
    model_type = "align_text_model"
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size=30522,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=512,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        bos_token_id=None,
        eos_token_id=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id


class AlignVisionConfig(PreTrainedConfig):
    model_type = "align_vision_model"
    base_config_key = "vision_config"

    def __init__(
        self,
        num_channels=3,
        image_size=600,
        width_coefficient=2.0,
        depth_coefficient=3.1,
        depth_divisor=8,
        kernel_sizes=None,
        in_channels=None,
        out_channels=None,
        depthwise_padding=None,
        strides=None,
        num_block_repeats=None,
        expand_ratios=None,
        squeeze_expansion_ratio=0.25,
        hidden_act="swish",
        hidden_dim=2560,
        pooling_type="mean",
        initializer_range=0.02,
        batch_norm_eps=0.001,
        batch_norm_momentum=0.99,
        drop_connect_rate=0.2,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if kernel_sizes is None:
            kernel_sizes = [3, 3, 5, 3, 5, 5, 3]
        if in_channels is None:
            in_channels = [32, 16, 24, 40, 80, 112, 192]
        if out_channels is None:
            out_channels = [16, 24, 40, 80, 112, 192, 320]
        if depthwise_padding is None:
            depthwise_padding = []
        if strides is None:
            strides = [1, 2, 2, 2, 1, 2, 1]
        if num_block_repeats is None:
            num_block_repeats = [1, 2, 2, 3, 3, 4, 1]
        if expand_ratios is None:
            expand_ratios = [1, 6, 6, 6, 6, 6, 6]
        self.num_channels = num_channels
        self.image_size = image_size
        self.width_coefficient = width_coefficient
        self.depth_coefficient = depth_coefficient
        self.depth_divisor = depth_divisor
        self.kernel_sizes = kernel_sizes
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.depthwise_padding = depthwise_padding
        self.strides = strides
        self.num_block_repeats = num_block_repeats
        self.expand_ratios = expand_ratios
        self.squeeze_expansion_ratio = squeeze_expansion_ratio
        self.hidden_act = hidden_act
        self.hidden_dim = hidden_dim
        self.pooling_type = pooling_type
        self.initializer_range = initializer_range
        self.batch_norm_eps = batch_norm_eps
        self.batch_norm_momentum = batch_norm_momentum
        self.drop_connect_rate = drop_connect_rate
        self.num_hidden_layers = sum(num_block_repeats) * 4


class AlignConfig(PreTrainedConfig):
    model_type = "align"

    def __init__(
        self,
        text_config=None,
        vision_config=None,
        projection_dim=640,
        temperature_init_value=1.0,
        initializer_range=0.02,
        **kwargs,
    ):
        if text_config is None:
            text_config = AlignTextConfig()
        elif isinstance(text_config, dict):
            text_config = AlignTextConfig(**text_config)
        if vision_config is None:
            vision_config = AlignVisionConfig()
        elif isinstance(vision_config, dict):
            vision_config = AlignVisionConfig(**vision_config)
        self.text_config = text_config
        self.vision_config = vision_config
        self.projection_dim = projection_dim
        self.temperature_init_value = temperature_init_value
        self.initializer_range = initializer_range
        super().__init__(**kwargs)


__all__ = ["AlignTextConfig", "AlignVisionConfig", "AlignConfig"]
