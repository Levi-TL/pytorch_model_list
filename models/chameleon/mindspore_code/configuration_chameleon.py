# Copyright 2025 Chameleon configuration - MindSpore version
try:
    from .utils import PreTrainedConfig, logging
except ImportError:
    from utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)


class ChameleonVQVAEConfig(PreTrainedConfig):
    """
    Configuration for Chameleon VQ-VAE model.
    """
    model_type = "chameleon_vqgan"
    base_config_key = "vq_config"

    def __init__(
        self,
        embed_dim: int = 256,
        num_embeddings: int = 8192,
        double_latent: bool = False,
        latent_channels: int = 256,
        resolution: int = 512,
        in_channels: int = 3,
        base_channels: int = 128,
        channel_multiplier: list = None,
        num_res_blocks: int = 2,
        attn_resolutions: list = None,
        dropout: float = 0.0,
        attn_type: str = "vanilla",
        initializer_range: float = 0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.embed_dim = embed_dim
        self.num_embeddings = num_embeddings
        self.double_latent = double_latent
        self.latent_channels = latent_channels
        self.resolution = resolution
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.channel_multiplier = channel_multiplier if channel_multiplier is not None else [1, 1, 2, 2, 4]
        self.num_res_blocks = num_res_blocks
        self.attn_resolutions = attn_resolutions
        self.dropout = dropout
        self.attn_type = attn_type
        self.initializer_range = initializer_range


class ChameleonConfig(PreTrainedConfig):
    """
    Configuration for Chameleon model.
    """
    model_type = "chameleon"
    sub_configs = {"vq_config": ChameleonVQVAEConfig}

    def __init__(
        self,
        vocab_size: int = 65536,
        hidden_size: int = 4096,
        intermediate_size: int = 11008,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 32,
        hidden_act: str = "silu",
        max_position_embeddings: int = 4096,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-05,
        use_cache: bool = True,
        pad_token_id: int = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = False,
        rope_parameters: dict = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        model_parallel_size: int = 1,
        swin_norm: bool = False,
        vq_config: dict = None,
        vocabulary_map: dict = None,
        mlp_bias: bool = False,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.model_parallel_size = model_parallel_size
        self.swin_norm = swin_norm
        self.rope_parameters = rope_parameters
        self.mlp_bias = mlp_bias

        if vq_config is None:
            vq_config = {}
            logger.info("vq_config is None. initializing the ChameleonVQConfig with default values.")

        self.vq_config = ChameleonVQVAEConfig(**vq_config)

        self.vocabulary_map = vocabulary_map
        self.image_token_id = vocabulary_map.get("<image>") if vocabulary_map is not None else None

        self.tie_word_embeddings = tie_word_embeddings
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        super().__init__(**kwargs)


__all__ = ["ChameleonConfig", "ChameleonVQVAEConfig"]
