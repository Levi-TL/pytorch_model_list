# Copyright 2021 Blenderbot configuration
try:
    from utils import PreTrainedConfig, logging
except ImportError:
    from .utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class BlenderbotConfig(PreTrainedConfig):
    """Blenderbot configuration - simplified"""
    model_type = "blenderbot"
    
    def __init__(
        self,
        vocab_size=8008,
        d_model=2560,
        encoder_layers=2,
        decoder_layers=24,
        encoder_attention_heads=32,
        decoder_attention_heads=32,
        decoder_ffn_dim=10240,
        encoder_ffn_dim=10240,
        activation_function="gelu",
        dropout=0.1,
        attention_dropout=0.1,
        activation_dropout=0.0,
        max_position_embeddings=128,
        init_std=0.02,
        scale_embedding=True,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        is_encoder_decoder=True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers
        self.encoder_attention_heads = encoder_attention_heads
        self.decoder_attention_heads = decoder_attention_heads
        self.decoder_ffn_dim = decoder_ffn_dim
        self.encoder_ffn_dim = encoder_ffn_dim
        self.activation_function = activation_function
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.max_position_embeddings = max_position_embeddings
        self.init_std = init_std
        self.scale_embedding = scale_embedding
        
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            is_encoder_decoder=is_encoder_decoder,
            **kwargs
        )

__all__ = ["BlenderbotConfig"]
