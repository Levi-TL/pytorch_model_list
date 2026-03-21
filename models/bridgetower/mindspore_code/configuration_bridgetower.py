"""BridgeTower model configuration for MindSpore"""

from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class BridgeTowerVisionConfig(PreTrainedConfig):
    """
    Configuration class for BridgeTower vision model.

    Args:
        hidden_size: Dimensionality of the encoder layers
        num_hidden_layers: Number of hidden layers in visual encoder
        num_channels: Number of input channels
        patch_size: Size of each patch
        image_size: Size of input image
        initializer_factor: Factor for initializing weight matrices
        layer_norm_eps: Epsilon for layer normalization
        stop_gradient: Whether to stop gradient for training
        share_layernorm: Whether LayerNorm layers are shared
        remove_last_layer: Whether to remove the last layer
    """

    model_type = "bridgetower_vision_model"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size=768,
        num_hidden_layers=12,
        num_channels=3,
        patch_size=16,
        image_size=288,
        initializer_factor=1,
        layer_norm_eps=1e-05,
        stop_gradient=False,
        share_layernorm=True,
        remove_last_layer=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.image_size = image_size
        self.initializer_factor = initializer_factor
        self.layer_norm_eps = layer_norm_eps
        self.stop_gradient = stop_gradient
        self.share_layernorm = share_layernorm
        self.remove_last_layer = remove_last_layer


class BridgeTowerTextConfig(PreTrainedConfig):
    """
    Configuration class for BridgeTower text model (based on RoBERTa).

    Args:
        vocab_size: Vocabulary size of the model
        hidden_size: Dimensionality of the encoder layers
        num_hidden_layers: Number of hidden layers
        num_attention_heads: Number of attention heads
        intermediate_size: Dimensionality of feed-forward layers
        hidden_act: Activation function
        hidden_dropout_prob: Dropout probability
        attention_probs_dropout_prob: Attention dropout probability
        max_position_embeddings: Maximum sequence length
        type_vocab_size: Vocabulary size of token type ids
        initializer_factor: Factor for initializing weight matrices
        layer_norm_eps: Epsilon for layer normalization
        pad_token_id: ID of padding token
        bos_token_id: ID of beginning of sequence token
        eos_token_id: ID of end of sequence token
        use_cache: Whether to use cache
        is_decoder: Whether the model is used as decoder
        add_cross_attention: Whether to add cross attention layers
    """

    model_type = "bridgetower_text_model"
    base_config_key = "text_config"

    def __init__(
        self,
        vocab_size=50265,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        initializer_factor=1,
        intermediate_size=3072,
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=514,
        type_vocab_size=1,
        layer_norm_eps=1e-05,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        use_cache=True,
        is_decoder=False,
        add_cross_attention=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.is_decoder = is_decoder
        self.add_cross_attention = add_cross_attention
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.initializer_factor = initializer_factor
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.type_vocab_size = type_vocab_size
        self.layer_norm_eps = layer_norm_eps
        self.use_cache = use_cache
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id


class BridgeTowerConfig(PreTrainedConfig):
    """
    Configuration class for BridgeTower model.

    Args:
        share_cross_modal_transformer_layers: Whether cross modal transformer layers are shared
        hidden_act: Non-linear activation function
        hidden_size: Dimensionality of the encoder layers
        initializer_factor: Factor for initializing weight matrices
        layer_norm_eps: Epsilon for layer normalization
        share_link_tower_layers: Whether link tower layers are shared
        link_tower_type: Type of the bridge/link layer
        num_attention_heads: Number of attention heads
        num_hidden_layers: Number of hidden layers in cross-modal encoder
        tie_word_embeddings: Whether to tie input and output embeddings
        init_layernorm_from_vision_encoder: Whether to init LayerNorm from vision encoder
        text_config: Dictionary of text configuration options
        vision_config: Dictionary of vision configuration options
    """

    model_type = "bridgetower"

    def __init__(
        self,
        share_cross_modal_transformer_layers=True,
        hidden_act="gelu",
        hidden_size=768,
        initializer_factor=1,
        layer_norm_eps=1e-05,
        share_link_tower_layers=False,
        link_tower_type="add",
        num_attention_heads=12,
        num_hidden_layers=6,
        tie_word_embeddings=False,
        init_layernorm_from_vision_encoder=False,
        text_config=None,
        vision_config=None,
        **kwargs,
    ):
        # Remove legacy kwargs
        _ = kwargs.pop("text_config_dict", None)
        _ = kwargs.pop("vision_config_dict", None)

        self.share_cross_modal_transformer_layers = share_cross_modal_transformer_layers
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.initializer_factor = initializer_factor
        self.layer_norm_eps = layer_norm_eps
        self.share_link_tower_layers = share_link_tower_layers
        self.link_tower_type = link_tower_type
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.tie_word_embeddings = tie_word_embeddings
        self.init_layernorm_from_vision_encoder = init_layernorm_from_vision_encoder

        if text_config is None:
            text_config = BridgeTowerTextConfig()
            logger.info("`text_config` is `None`. initializing with default values.")
        elif isinstance(text_config, dict):
            text_config = BridgeTowerTextConfig(**text_config)

        if vision_config is None:
            vision_config = BridgeTowerVisionConfig()
            logger.info("`vision_config` is `None`. initializing with default values.")
        elif isinstance(vision_config, dict):
            vision_config = BridgeTowerVisionConfig(**vision_config)

        self.text_config = text_config
        self.vision_config = vision_config
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(**kwargs)


__all__ = ["BridgeTowerConfig", "BridgeTowerTextConfig", "BridgeTowerVisionConfig"]
