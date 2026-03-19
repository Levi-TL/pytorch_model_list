# Copyright 2023 CLVP configuration - decoupled MindSpore version
from utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class ClvpEncoderConfig(PreTrainedConfig):
    """Configuration for CLVP text or speech encoder"""
    model_type = "clvp_encoder"
    
    def __init__(
        self,
        vocab_size=256,
        hidden_size=768,
        intermediate_size=1536,
        projection_dim=768,
        num_hidden_layers=20,
        num_attention_heads=12,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        attention_dropout=0.1,
        dropout=0.1,
        use_rotary_embedding=True,
        use_attention_bias=False,
        summary_type="mean",
        initializer_factor=1.0,
        bos_token_id=255,
        eos_token_id=0,
        pad_token_id=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.projection_dim = projection_dim
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.layer_norm_eps = layer_norm_eps
        self.hidden_act = hidden_act
        self.initializer_factor = initializer_factor
        self.attention_dropout = attention_dropout
        self.dropout = dropout
        self.use_rotary_embedding = use_rotary_embedding
        self.use_attention_bias = use_attention_bias
        self.summary_type = summary_type
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

class ClvpConfig(PreTrainedConfig):
    """Main configuration for CLVP model"""
    model_type = "clvp"
    
    def __init__(
        self,
        text_config=None,
        speech_config=None,
        projection_dim=768,
        logit_scale_init_value=2.6592,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        if text_config is None:
            text_config = ClvpEncoderConfig(
                vocab_size=256, bos_token_id=255, eos_token_id=0, summary_type="mean"
            )
            logger.info("`text_config` is `None`. initializing the `ClvpEncoderConfig` with default text values.")
        elif isinstance(text_config, dict):
            text_config = ClvpEncoderConfig(**text_config)

        if speech_config is None:
            speech_config = ClvpEncoderConfig(
                vocab_size=256, bos_token_id=255, eos_token_id=0, summary_type="mean"
            )
            logger.info("`speech_config` is `None`. initializing the `ClvpEncoderConfig` with default speech values.")
        elif isinstance(speech_config, dict):
            speech_config = ClvpEncoderConfig(**speech_config)

        self.text_config = text_config
        self.speech_config = speech_config
        self.projection_dim = projection_dim
        self.logit_scale_init_value = logit_scale_init_value

__all__ = ["ClvpConfig", "ClvpEncoderConfig"]
