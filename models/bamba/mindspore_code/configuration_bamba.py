# Copyright 2024 IBM and the HuggingFace Inc. team. All rights reserved.
"""Bamba model configuration - MindSpore version"""

try:
    from utils import PreTrainedConfig, logging
except ImportError:
    from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class BambaConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of a [`BambaModel`].
    The BambaModel is a hybrid mamba2 architecture with SwiGLU.

    Args:
        vocab_size (`int`, *optional*, defaults to 128000):
            Vocabulary size of the Bamba model.
        tie_word_embeddings (`bool`, *optional*, defaults to `False`):
            Whether to tie input and output word embeddings.
        hidden_size (`int`, *optional*, defaults to 4096):
            Dimension of the hidden representations.
        intermediate_size (`int`, *optional*, defaults to 14336):
            Dimension of the MLP representations.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of hidden layers.
        num_attention_heads (`int`, *optional*, defaults to 32):
            Number of attention heads.
        num_key_value_heads (`int`, *optional*, defaults to 8):
            Number of key/value heads for GQA.
        hidden_act (`str` or `function`, *optional*, defaults to `"silu"`):
            The non-linear activation function.
        initializer_range (`float`, *optional*, defaults to 0.02):
            Standard deviation for weight initialization.
        rms_norm_eps (`float`, *optional*, defaults to 1e-05):
            Epsilon for RMS normalization.
        use_cache (`bool`, *optional*, defaults to `True`):
            Whether to use cache.
        num_logits_to_keep (`int` or `None`, *optional*, defaults to 1):
            Number of prompt logits to calculate.
        pad_token_id (`int`, *optional*, defaults to 0):
            Padding token id.
        bos_token_id (`int`, *optional*, defaults to 1):
            Beginning of sequence token id.
        eos_token_id (`int`, *optional*, defaults to 2):
            End of sequence token id.
        max_position_embeddings (`int`, *optional*, defaults to 262144):
            Maximum position embeddings.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            Dropout ratio for attention.
        attn_layer_indices (`list`, *optional*):
            Layer indices for attention layers.
        mamba_n_heads (`int`, *optional*, defaults to 128):
            Number of mamba heads.
        mamba_d_head (`int`, *optional*, defaults to `"auto"`):
            Head dimension.
        mamba_n_groups (`int`, *optional*, defaults to 1):
            Number of mamba groups.
        mamba_d_state (`int`, *optional*, defaults to 256):
            Mamba state dimension.
        mamba_d_conv (`int`, *optional*, defaults to 4):
            Mamba convolution kernel size.
        mamba_expand (`int`, *optional*, defaults to 2):
            Mamba expansion factor.
        mamba_chunk_size (`int`, *optional*, defaults to 256):
            Chunk size for mamba.
        mamba_conv_bias (`bool`, *optional*, defaults to `True`):
            Whether to use bias in mamba convolution.
        mamba_proj_bias (`bool`, *optional*, defaults to `False`):
            Whether to use bias in mamba projections.
        time_step_min (`float`, *optional*, defaults to 0.001):
            Minimum time step.
        time_step_max (`float`, *optional*, defaults to 0.1):
            Maximum time step.
    """

    model_type = "bamba"

    def __init__(
        self,
        vocab_size=128000,
        tie_word_embeddings=False,
        hidden_size=4096,
        intermediate_size=14336,
        num_hidden_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        hidden_act="silu",
        initializer_range=0.02,
        rms_norm_eps=1e-5,
        use_cache=True,
        num_logits_to_keep=1,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        max_position_embeddings=262144,
        attention_dropout=0.0,
        attn_layer_indices=None,
        mamba_n_heads=128,
        mamba_d_head="auto",
        mamba_n_groups=1,
        mamba_d_state=256,
        mamba_d_conv=4,
        mamba_expand=2,
        mamba_chunk_size=256,
        mamba_conv_bias=True,
        mamba_proj_bias=False,
        time_step_min=0.001,
        time_step_max=0.1,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.tie_word_embeddings = tie_word_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads if num_key_value_heads is not None else num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.num_logits_to_keep = num_logits_to_keep
        self.max_position_embeddings = max_position_embeddings
        self.attention_dropout = attention_dropout
        self.attn_layer_indices = attn_layer_indices

        # Mamba specific
        mamba_intermediate = mamba_expand * hidden_size
        if mamba_intermediate % mamba_n_heads != 0:
            raise ValueError("mamba_n_heads must divide mamba_expand * hidden_size")

        if mamba_d_head == "auto":
            mamba_d_head = mamba_intermediate // mamba_n_heads

        if mamba_d_head * mamba_n_heads != mamba_intermediate:
            raise ValueError("Mamba head dimensions do not match intermediate_size")

        self.mamba_n_heads = mamba_n_heads
        self.mamba_d_head = mamba_d_head
        self.mamba_n_groups = mamba_n_groups
        self.mamba_d_state = mamba_d_state
        self.mamba_d_conv = mamba_d_conv
        self.mamba_expand = mamba_expand
        self.mamba_chunk_size = mamba_chunk_size
        self.mamba_conv_bias = mamba_conv_bias
        self.mamba_proj_bias = mamba_proj_bias
        self.time_step_min = time_step_min
        self.time_step_max = time_step_max

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            **kwargs
        )

    @property
    def layers_block_type(self):
        return [
            "attention" if (self.attn_layer_indices and i in self.attn_layer_indices) else "mamba"
            for i in range(self.num_hidden_layers)
        ]


__all__ = ["BambaConfig"]
