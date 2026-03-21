# Copyright 2025 BLT configuration - decoupled MindSpore version
from utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class BltConfig(PreTrainedConfig):
    """Configuration for BLT model"""
    model_type = "blt"
    
    def __init__(
        self,
        vocab_size=260,
        hidden_size=1024,
        num_attention_heads=16,
        num_hidden_layers=8,
        intermediate_size=2816,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        dropout=0.0,
        max_position_embeddings=24576,
        initializer_range=0.02,
        **kwargs,
    ):
        super().__init__(**kwargs)
        
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.rms_norm_eps = rms_norm_eps
        self.dropout = dropout
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range

__all__ = ["BltConfig"]
