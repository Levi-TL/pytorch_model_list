# Copyright 2025 Cohere team. All rights reserved.
# AyaVision model configuration - decoupled version

from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class SiglipVisionConfig(PreTrainedConfig):
    """Simplified SigLIP vision config for AyaVision."""
    model_type = "siglip_vision_model"

    def __init__(
        self,
        hidden_size=1152,
        intermediate_size=4304,
        num_hidden_layers=26,
        num_attention_heads=14,
        patch_size=14,
        image_size=384,
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
        vision_use_head=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.patch_size = patch_size
        self.image_size = image_size
        self.layer_norm_eps = layer_norm_eps
        self.attention_dropout = attention_dropout
        self.vision_use_head = vision_use_head


class Cohere2Config(PreTrainedConfig):
    """Simplified Cohere2 text config for AyaVision."""
    model_type = "cohere2"

    def __init__(
        self,
        vocab_size=256000,
        hidden_size=4096,
        intermediate_size=12800,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        max_position_embeddings=8192,
        layer_norm_eps=1e-5,
        rope_theta=500000.0,
        tie_word_embeddings=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_eps = layer_norm_eps
        self.rope_theta = rope_theta
        self.tie_word_embeddings = tie_word_embeddings


class AyaVisionConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`AyaVisionForConditionalGeneration`].
    """

    model_type = "aya_vision"
    attribute_map = {
        "image_token_id": "image_token_index",
    }
    sub_configs = {"text_config": Cohere2Config, "vision_config": SiglipVisionConfig}

    def __getattr__(self, name):
        # Support attribute mapping
        if name in self.attribute_map:
            return getattr(self, self.attribute_map[name], None)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def __init__(
        self,
        vision_config=None,
        text_config=None,
        vision_feature_select_strategy="full",
        vision_feature_layer=-1,
        downsample_factor=2,
        adapter_layer_norm_eps=1e-6,
        image_token_index=999,  # Use a value within vocab range for testing
        tie_word_embeddings=True,
        **kwargs,
    ):
        self.image_token_index = image_token_index
        self.downsample_factor = downsample_factor
        self.adapter_layer_norm_eps = adapter_layer_norm_eps
        self.tie_word_embeddings = tie_word_embeddings
        if vision_feature_select_strategy not in ["default", "full"]:
            raise ValueError(
                "vision_feature_select_strategy should be one of 'default', 'full'."
                f"Got: {vision_feature_select_strategy}"
            )

        self.vision_feature_select_strategy = vision_feature_select_strategy
        self.vision_feature_layer = vision_feature_layer

        if isinstance(vision_config, dict):
            vision_config = SiglipVisionConfig(**vision_config)
        elif vision_config is None:
            # Use image_size that works well with patch_size to get perfect square patches
            # 336/14 = 24, so 24x24 = 576 patches - perfect square
            # Use hidden_size=1024 which is divisible by 16 (num_attention_heads)
            vision_config = SiglipVisionConfig(
                hidden_size=1024,
                intermediate_size=4096,
                patch_size=14,
                image_size=336,  # 336/14 = 24, 24x24 = 576 patches
                num_hidden_layers=4,  # Reduced for faster testing
                num_attention_heads=16,  # 1024/16 = 64 (divisible)
                vision_use_head=False,
            )

        self.vision_config = vision_config

        if isinstance(text_config, dict):
            text_config = Cohere2Config(**text_config)
        elif text_config is None:
            # Use smaller config for faster testing
            text_config = Cohere2Config(
                vocab_size=1000,  # Reduced for faster testing
                hidden_size=1024,
                intermediate_size=4096,
                num_hidden_layers=4,  # Reduced for faster testing
                num_attention_heads=16,
            )

        self.text_config = text_config

        super().__init__(**kwargs)


__all__ = ["AyaVisionConfig", "SiglipVisionConfig", "Cohere2Config"]
