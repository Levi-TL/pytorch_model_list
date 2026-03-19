# Copyright 2021 CLIP configuration - decoupled MindSpore version
from utils import PreTrainedConfig, logging

logger = logging.get_logger(__name__)

class CLIPTextConfig(PreTrainedConfig):
    """Configuration for CLIP text encoder"""
    model_type = "clip_text_model"
    
    def __init__(
        self,
        vocab_size=49408,
        hidden_size=512,
        intermediate_size=2048,
        projection_dim=512,
        num_hidden_layers=12,
        num_attention_heads=8,
        max_position_embeddings=77,
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        attention_dropout=0.0,
        initializer_range=0.02,
        initializer_factor=1.0,
        pad_token_id=1,
        bos_token_id=49406,
        eos_token_id=49407,
        **kwargs,
    ):
        super().__init__(pad_token_id=pad_token_id, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.projection_dim = projection_dim
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_eps = layer_norm_eps
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.initializer_factor = initializer_factor
        self.attention_dropout = attention_dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

class CLIPVisionConfig(PreTrainedConfig):
    """Configuration for CLIP vision encoder"""
    model_type = "clip_vision_model"
    
    def __init__(
        self,
        hidden_size=768,
        intermediate_size=3072,
        projection_dim=512,
        num_hidden_layers=12,
        num_attention_heads=12,
        num_channels=3,
        image_size=224,
        patch_size=32,
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        attention_dropout=0.0,
        initializer_range=0.02,
        initializer_factor=1.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.projection_dim = projection_dim
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.image_size = image_size
        self.initializer_range = initializer_range
        self.initializer_factor = initializer_factor
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.hidden_act = hidden_act

class CLIPConfig(PreTrainedConfig):
    """Main configuration for CLIP model"""
    model_type = "clip"
    
    def __init__(
        self,
        text_config=None,
        vision_config=None,
        projection_dim=512,
        logit_scale_init_value=2.6592,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        if text_config is None:
            text_config = CLIPTextConfig()
            logger.info("`text_config` is `None`. initializing the `CLIPTextConfig` with default values.")
        elif isinstance(text_config, dict):
            text_config = CLIPTextConfig(**text_config)

        if vision_config is None:
            vision_config = CLIPVisionConfig()
            logger.info("`vision_config` is `None`. initializing the `CLIPVisionConfig` with default values.")
        elif isinstance(vision_config, dict):
            vision_config = CLIPVisionConfig(**vision_config)

        self.text_config = text_config
        self.vision_config = vision_config
        self.projection_dim = projection_dim
        self.logit_scale_init_value = logit_scale_init_value
        self.initializer_factor = 1.0

__all__ = ["CLIPConfig", "CLIPTextConfig", "CLIPVisionConfig"]
