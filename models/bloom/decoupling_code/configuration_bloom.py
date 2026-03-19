# Copyright 2022 Bloom configuration - decoupled version
try:
    from utils import PreTrainedConfig, logging
except ImportError:
    from .utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class BloomConfig(PreTrainedConfig):
    """Bloom configuration - simplified decoupled version
    
    Args:
        vocab_size: Vocabulary size (default 250880)
        hidden_size: Hidden dimension (default 64)
        n_layer: Number of layers (default 2)
        n_head: Number of attention heads (default 8)
        layer_norm_epsilon: Layer norm epsilon (default 1e-5)
        initializer_range: Weight initialization range (default 0.02)
        use_cache: Whether to use KV cache (default True)
        bos_token_id: BOS token id (default 1)
        eos_token_id: EOS token id (default 2)
        apply_residual_connection_post_layernorm: Whether to apply residual after LN (default False)
        hidden_dropout: Hidden dropout rate (default 0.0)
        attention_dropout: Attention dropout rate (default 0.0)
        tie_word_embeddings: Whether to tie embeddings (default True)
    """
    model_type = "bloom"

    def __init__(
        self,
        vocab_size=250880,
        hidden_size=64,
        n_layer=2,
        n_head=8,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        use_cache=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=None,
        apply_residual_connection_post_layernorm=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
        tie_word_embeddings=True,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.n_layer = n_layer
        self.n_head = n_head
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        self.apply_residual_connection_post_layernorm = apply_residual_connection_post_layernorm
        self.hidden_dropout = hidden_dropout
        self.attention_dropout = attention_dropout
        self.tie_word_embeddings = tie_word_embeddings
        
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            **kwargs
        )

__all__ = ["BloomConfig"]
