# Copyright 2022 Chinese-CLIP model - decoupled MindSpore version (simplified)
import math
from typing import Optional, Tuple, Union
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter, mint

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, ChineseCLIPOutput,
    logging, quick_gelu, gelu
)
from configuration_chinese_clip import ChineseCLIPConfig, ChineseCLIPTextConfig, ChineseCLIPVisionConfig

logger = logging.get_logger(__name__)

class ChineseCLIPAttention(nn.Cell):
    """Multi-head attention for ChineseCLIP"""
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        self.k_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        self.v_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        self.out_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        
        # Get dropout from config (different name for text vs vision)
        self.dropout = getattr(config, 'attention_probs_dropout_prob', 
                              getattr(config, 'attention_dropout', 0.0))
        self.softmax = nn.Softmax(axis=-1)
        self.dropout_layer = mint.nn.Dropout(p=self.dropout)

    def construct(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        attn_weights = ops.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = self.softmax(attn_weights)
        attn_weights = self.dropout_layer(attn_weights)
        
        attn_output = ops.matmul(attn_weights, v)
        attn_output = attn_output.transpose(0, 2, 1, 3).view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output

class ChineseCLIPMLP(nn.Cell):
    """MLP for ChineseCLIP"""
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Dense(config.hidden_size, config.intermediate_size, has_bias=True)
        self.fc2 = nn.Dense(config.intermediate_size, config.hidden_size, has_bias=True)
        
        # Choose activation based on config
        if config.hidden_act == "quick_gelu":
            self.activation = quick_gelu
        elif config.hidden_act == "gelu":
            self.activation = gelu
        else:
            self.activation = gelu
        
        self.dropout = mint.nn.Dropout(p=getattr(config, 'hidden_dropout_prob', 0.0))

    def construct(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class ChineseCLIPEncoderLayer(nn.Cell):
    """Transformer encoder layer for ChineseCLIP"""
    def __init__(self, config):
        super().__init__()
        self.self_attn = ChineseCLIPAttention(config)
        self.layer_norm1 = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.mlp = ChineseCLIPMLP(config)
        self.layer_norm2 = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class ChineseCLIPTextEmbeddings(nn.Cell):
    """Text embeddings for ChineseCLIP (BERT-style with token_type_embeddings)"""
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        self.LayerNorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(p=config.hidden_dropout_prob)
        self.expand_dims = ops.ExpandDims()

    def construct(self, input_ids, token_type_ids=None):
        seq_length = input_ids.shape[1]
        position_ids = ops.arange(seq_length).expand_dims(0)
        
        if token_type_ids is None:
            token_type_ids = ops.zeros_like(input_ids)
        
        word_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeddings + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class ChineseCLIPTextEncoder(nn.Cell):
    """Text encoder for ChineseCLIP (BERT-style)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = ChineseCLIPTextEmbeddings(config)
        self.encoder = nn.CellList([ChineseCLIPEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def construct(self, input_ids, token_type_ids=None, attention_mask=None):
        hidden_states = self.embeddings(input_ids, token_type_ids)
        
        if attention_mask is not None:
            attention_mask = ops.expand_dims(attention_mask, 1)
            attention_mask = ops.expand_dims(attention_mask, 1)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states, attention_mask)
        
        return hidden_states

class ChineseCLIPTextModel(PreTrainedModel):
    """ChineseCLIP text model"""
    config_class = ChineseCLIPTextConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.text_model = ChineseCLIPTextEncoder(config)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, token_type_ids=None, attention_mask=None):
        text_outputs = self.text_model(input_ids, token_type_ids, attention_mask)
        # Take the [CLS] token representation (first token)
        pooled_output = text_outputs[:, 0, :]
        return BaseModelOutputWithPooling(last_hidden_state=text_outputs, pooler_output=pooled_output)

class ChineseCLIPVisionEmbeddings(nn.Cell):
    """Vision embeddings for ChineseCLIP (Patch Embedding)"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        
        self.class_embedding = Parameter(ops.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(
            config.num_channels,
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            pad_mode='valid',
            has_bias=False
        )
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.expand_dims = ops.ExpandDims()

    def construct(self, pixel_values):
        batch_size = pixel_values.shape[0]
        patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.view(batch_size, self.embed_dim, -1)
        patch_embeds = patch_embeds.transpose(0, 2, 1)
        
        class_embeds = self.class_embedding.expand_dims(0).expand_dims(0)
        class_embeds = class_embeds.broadcast_to((batch_size, 1, self.embed_dim))
        embeddings = ops.concat([class_embeds, patch_embeds], axis=1)
        
        position_ids = ops.arange(embeddings.shape[1]).expand_dims(0)
        position_embeddings = self.position_embedding(position_ids)
        embeddings = embeddings + position_embeddings
        return embeddings

class ChineseCLIPVisionEncoder(nn.Cell):
    """Vision encoder for ChineseCLIP (ViT)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = ChineseCLIPVisionEmbeddings(config)
        self.encoder = nn.CellList([ChineseCLIPEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, pixel_values):
        hidden_states = self.embeddings(pixel_values)
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states)
        
        hidden_states = self.post_layernorm(hidden_states)
        return hidden_states

class ChineseCLIPVisionModel(PreTrainedModel):
    """ChineseCLIP vision model"""
    config_class = ChineseCLIPVisionConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.vision_model = ChineseCLIPVisionEncoder(config)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, pixel_values):
        vision_outputs = self.vision_model(pixel_values)
        # Take the [CLS] token representation (first token)
        pooled_output = vision_outputs[:, 0, :]
        return BaseModelOutputWithPooling(last_hidden_state=vision_outputs, pooler_output=pooled_output)

class ChineseCLIPPreTrainedModel(PreTrainedModel):
    """Base class for ChineseCLIP models"""
    config_class = ChineseCLIPConfig

class ChineseCLIPModel(ChineseCLIPPreTrainedModel):
    """Complete ChineseCLIP model"""
    def __init__(self, config: ChineseCLIPConfig):
        super().__init__(config)
        
        if not isinstance(config.text_config, ChineseCLIPTextConfig):
            config.text_config = ChineseCLIPTextConfig(**config.text_config)
        if not isinstance(config.vision_config, ChineseCLIPVisionConfig):
            config.vision_config = ChineseCLIPVisionConfig(**config.vision_config)
        
        self.text_model = ChineseCLIPTextModel(config.text_config)
        self.vision_model = ChineseCLIPVisionModel(config.vision_config)
        
        self.text_projection = nn.Dense(config.text_config.hidden_size, config.projection_dim, has_bias=False)
        self.visual_projection = nn.Dense(config.vision_config.hidden_size, config.projection_dim, has_bias=False)
        
        self.logit_scale = Parameter(mnp.full((), config.logit_scale_init_value, dtype=mindspore.float32))
        
        self.post_init()
        self.l2_normalize = ops.L2Normalize(axis=-1, epsilon=1e-12)
        self.matmul = ops.MatMul(transpose_b=True)

    def post_init(self):
        pass

    def construct(self, input_ids=None, pixel_values=None, token_type_ids=None, attention_mask=None):
        text_embeds = None
        image_embeds = None
        
        if input_ids is not None:
            text_outputs = self.text_model(input_ids, token_type_ids, attention_mask)
            text_embeds = self.text_projection(text_outputs.pooler_output)
            text_embeds = self.l2_normalize(text_embeds)
        
        if pixel_values is not None:
            vision_outputs = self.vision_model(pixel_values)
            image_embeds = self.visual_projection(vision_outputs.pooler_output)
            image_embeds = self.l2_normalize(image_embeds)
        
        logits_per_image = None
        logits_per_text = None
        
        if text_embeds is not None and image_embeds is not None:
            logit_scale = ops.exp(self.logit_scale)
            logits_per_image = logit_scale * self.matmul(image_embeds, text_embeds)
            logits_per_text = logits_per_image.transpose()
        
        return ChineseCLIPOutput(
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds
        )

__all__ = [
    "ChineseCLIPConfig",
    "ChineseCLIPTextConfig", 
    "ChineseCLIPVisionConfig",
    "ChineseCLIPPreTrainedModel",
    "ChineseCLIPModel",
    "ChineseCLIPTextModel",
    "ChineseCLIPVisionModel",
]
