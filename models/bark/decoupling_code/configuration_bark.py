# Copyright 2023 The Suno AI Authors and The HuggingFace Inc. team. All rights reserved.
"""BARK model configuration - decoupled version"""

try:
    from utils import PreTrainedConfig, logging
except ImportError:
    from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class BarkSubModelConfig(PreTrainedConfig):
    """Base configuration for Bark sub-models"""
    keys_to_ignore_at_inference = ["past_key_values"]

    attribute_map = {
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "num_layers",
        "vocab_size": "input_vocab_size",
        "window_size": "block_size",
    }

    def __init__(
        self,
        block_size=1024,
        input_vocab_size=10048,
        output_vocab_size=10048,
        num_layers=12,
        num_heads=12,
        hidden_size=768,
        dropout=0.0,
        bias=True,
        initializer_range=0.02,
        use_cache=True,
        **kwargs,
    ):
        self.block_size = block_size
        self.input_vocab_size = input_vocab_size
        self.output_vocab_size = output_vocab_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.bias = bias
        self.use_cache = use_cache
        self.initializer_range = initializer_range

        super().__init__(**kwargs)


class BarkSemanticConfig(BarkSubModelConfig):
    """Configuration for Bark semantic (text-to-semantic) sub-model"""
    model_type = "semantic"
    base_config_key = "semantic_config"


class BarkCoarseConfig(BarkSubModelConfig):
    """Configuration for Bark coarse acoustics sub-model"""
    model_type = "coarse_acoustics"
    base_config_key = "coarse_acoustics_config"


class BarkFineConfig(BarkSubModelConfig):
    """Configuration for Bark fine acoustics sub-model"""
    model_type = "fine_acoustics"
    base_config_key = "fine_acoustics_config"

    def __init__(self, tie_word_embeddings=True, n_codes_total=8, n_codes_given=1, **kwargs):
        self.n_codes_total = n_codes_total
        self.n_codes_given = n_codes_given
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(**kwargs)


class BarkConfig(PreTrainedConfig):
    """Main configuration for Bark model

    Args:
        semantic_config: Configuration of the semantic sub-model
        coarse_acoustics_config: Configuration of the coarse acoustics sub-model
        fine_acoustics_config: Configuration of the fine acoustics sub-model
        codec_config: Configuration of the codec sub-model
        initializer_range: Standard deviation for weight initialization
    """
    model_type = "bark"

    def __init__(
        self,
        semantic_config: dict = None,
        coarse_acoustics_config: dict = None,
        fine_acoustics_config: dict = None,
        codec_config: dict = None,
        initializer_range=0.02,
        **kwargs,
    ):
        if semantic_config is None:
            semantic_config = BarkSemanticConfig()
        elif isinstance(semantic_config, dict):
            semantic_config = BarkSemanticConfig(**semantic_config)

        if coarse_acoustics_config is None:
            coarse_acoustics_config = BarkCoarseConfig()
        elif isinstance(coarse_acoustics_config, dict):
            coarse_acoustics_config = BarkCoarseConfig(**coarse_acoustics_config)

        if fine_acoustics_config is None:
            fine_acoustics_config = BarkFineConfig()
        elif isinstance(fine_acoustics_config, dict):
            fine_acoustics_config = BarkFineConfig(**fine_acoustics_config)

        # For codec, we just store a placeholder since encodec is external
        if codec_config is None:
            codec_config = {}

        self.semantic_config = semantic_config
        self.coarse_acoustics_config = coarse_acoustics_config
        self.fine_acoustics_config = fine_acoustics_config
        self.codec_config = codec_config
        self.initializer_range = initializer_range

        super().__init__(**kwargs)


__all__ = [
    "BarkSubModelConfig",
    "BarkSemanticConfig",
    "BarkCoarseConfig",
    "BarkFineConfig",
    "BarkConfig",
]
