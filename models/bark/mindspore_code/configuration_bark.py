# Copyright 2023 Bark configuration - MindSpore version
try:
    from utils import PreTrainedConfig, logging
except ImportError:
    from .utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class BarkSubModelConfig(PreTrainedConfig):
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
    model_type = "semantic"

class BarkCoarseConfig(BarkSubModelConfig):
    model_type = "coarse_acoustics"

class BarkFineConfig(BarkSubModelConfig):
    model_type = "fine_acoustics"
    def __init__(self, tie_word_embeddings=True, n_codes_total=8, n_codes_given=1, **kwargs):
        self.n_codes_total = n_codes_total
        self.n_codes_given = n_codes_given
        super().__init__(**kwargs)

class BarkConfig(PreTrainedConfig):
    def __init__(
        self,
        semantic_config=None,
        coarse_acoustics_config=None,
        fine_acoustics_config=None,
        codec_config=None,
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

        self.semantic_config = semantic_config
        self.coarse_acoustics_config = coarse_acoustics_config
        self.fine_acoustics_config = fine_acoustics_config
        self.codec_config = codec_config or {}
        self.initializer_range = initializer_range
        super().__init__(**kwargs)

__all__ = ["BarkSubModelConfig", "BarkSemanticConfig", "BarkCoarseConfig", "BarkFineConfig", "BarkConfig"]
