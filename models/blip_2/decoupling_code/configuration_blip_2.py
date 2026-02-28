# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# BLIP-2 解耦配置：仅依赖本地 utils，不依赖 transformers。

from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class Blip2VisionConfig(PreTrainedConfig):
    model_type = "blip_2_vision_model"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size=1408,
        intermediate_size=6144,
        num_hidden_layers=39,
        num_attention_heads=16,
        image_size=224,
        patch_size=14,
        hidden_act="gelu",
        layer_norm_eps=1e-6,
        attention_dropout=0.0,
        initializer_range=1e-10,
        qkv_bias=True,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.patch_size = patch_size
        self.image_size = image_size
        self.initializer_range = initializer_range
        self.attention_dropout = attention_dropout
        self.layer_norm_eps = layer_norm_eps
        self.hidden_act = hidden_act
        self.qkv_bias = qkv_bias
        self._attn_implementation = getattr(self, "_attn_implementation", "eager")


class Blip2QFormerConfig(PreTrainedConfig):
    model_type = "blip_2_qformer"
    base_config_key = "qformer_config"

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
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
        cross_attention_frequency=2,
        encoder_hidden_size=1408,
        use_qformer_text_input=False,
        chunk_size_feed_forward=0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.pad_token_id = pad_token_id
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.hidden_act = hidden_act
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.cross_attention_frequency = cross_attention_frequency
        self.encoder_hidden_size = encoder_hidden_size
        self.use_qformer_text_input = use_qformer_text_input
        self.chunk_size_feed_forward = chunk_size_feed_forward
        self._attn_implementation = getattr(self, "_attn_implementation", "eager")


# 解耦：用占位 text config 替代 CONFIG_MAPPING["opt"]，与 OPT 兼容的 model_type
class Blip2TextConfig(PreTrainedConfig):
    """占位：与 OPT 等 decoder-only LM 配置兼容，供 Blip2Config 使用。"""
    model_type = "opt"

    def __init__(self, **kwargs):
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
        self.hidden_size = kwargs.pop("hidden_size", 2560)
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            if not hasattr(self, k):
                setattr(self, k, v)


CONFIG_MAPPING = {"opt": Blip2TextConfig}
MODEL_FOR_CAUSAL_LM_MAPPING_NAMES = frozenset({"opt", "llama", "bloom", "gpt2"})


class Blip2Config(PreTrainedConfig):
    model_type = "blip-2"
    attribute_map = {"image_token_id": "image_token_index"}
    sub_configs = {"text_config": Blip2TextConfig, "qformer_config": Blip2QFormerConfig, "vision_config": Blip2VisionConfig}

    def __init__(
        self,
        vision_config=None,
        qformer_config=None,
        text_config=None,
        num_query_tokens=32,
        image_text_hidden_size=256,
        image_token_index=None,
        **kwargs,
    ):
        if text_config is None:
            text_config = CONFIG_MAPPING["opt"]()
            logger.info("text_config is None. Initializing the text config with default values (`OPTConfig`).")
        elif isinstance(text_config, dict):
            text_model_type = text_config.get("model_type", "opt")
            text_config = CONFIG_MAPPING.get(text_model_type, Blip2TextConfig)(**text_config)

        if qformer_config is None:
            qformer_config = Blip2QFormerConfig()
            logger.info("qformer_config is None. Initializing the Blip2QFormerConfig with default values.")
        elif isinstance(qformer_config, dict):
            qformer_config = Blip2QFormerConfig(**qformer_config)

        if vision_config is None:
            vision_config = Blip2VisionConfig()
            logger.info("`vision_config` is `None`. initializing the `Blip2VisionConfig` with default values.")
        elif isinstance(vision_config, dict):
            vision_config = Blip2VisionConfig(**vision_config)

        self.text_config = text_config
        self.vision_config = vision_config
        self.qformer_config = qformer_config
        self.num_query_tokens = num_query_tokens
        self.image_text_hidden_size = image_text_hidden_size
        self.image_token_index = image_token_index
        self.qformer_config.encoder_hidden_size = self.vision_config.hidden_size
        self.use_decoder_only_language_model = getattr(
            self.text_config, "model_type", "opt"
        ) in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
        self.initializer_factor = 1.0
        self.initializer_range = 0.02
        kwargs["is_encoder_decoder"] = getattr(self.text_config, "is_encoder_decoder", False)
        super().__init__(**kwargs)


__all__ = ["Blip2Config", "Blip2QFormerConfig", "Blip2VisionConfig", "Blip2TextConfig"]
