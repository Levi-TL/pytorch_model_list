# Copyright 2023 Bros configuration - decoupled version
# Use try/except for both import styles
try:
    from utils import PreTrainedConfig, logging
except ImportError:
    # For when running as standalone
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class BrosConfig(PreTrainedConfig):
    """Bros configuration - document understanding model with bounding box
    
    Args:
        vocab_size: Vocabulary size (default 30522)
        hidden_size: Hidden dimension (default 768)
        num_hidden_layers: Number of layers (default 12)
        num_attention_heads: Number of attention heads (default 12)
        intermediate_size: FFN intermediate size (default 3072)
        hidden_act: Activation function (default gelu)
        hidden_dropout_prob: Hidden dropout (default 0.1)
        attention_probs_dropout_prob: Attention dropout (default 0.1)
        max_position_embeddings: Max position (default 512)
        dim_bbox: Bounding box dimension (default 8)
        bbox_scale: Bounding box scale (default 100.0)
    """
    model_type = "bros"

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
        dim_bbox=8,
        bbox_scale=100.0,
        n_relations=1,
        classifier_dropout_prob=0.1,
        is_decoder=False,
        add_cross_attention=False,
        **kwargs,
    ):
        self.is_decoder = is_decoder
        self.add_cross_attention = add_cross_attention
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.pad_token_id = pad_token_id
        self.dim_bbox = dim_bbox
        self.bbox_scale = bbox_scale
        self.n_relations = n_relations
        self.classifier_dropout_prob = classifier_dropout_prob
        # Computed values
        self.dim_bbox_sinusoid_emb_2d = self.hidden_size // 4
        self.dim_bbox_sinusoid_emb_1d = self.dim_bbox_sinusoid_emb_2d // self.dim_bbox
        self.dim_bbox_projection = self.hidden_size // self.num_attention_heads
        
        super().__init__(pad_token_id=pad_token_id, **kwargs)

__all__ = ["BrosConfig"]
