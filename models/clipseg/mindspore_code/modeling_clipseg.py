# Copyright 2022 CLIPSeg model - decoupled MindSpore version (simplified)
import math
from typing import Optional, Tuple, Union, List
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter, mint

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, CLIPSegOutput, CLIPSegImageSegmentationOutput,
    logging, quick_gelu
)
from configuration_clipseg import CLIPSegConfig, CLIPSegTextConfig, CLIPSegVisionConfig

logger = logging.get_logger(__name__)

class CLIPSegAttention(nn.Cell):
    """Multi-head attention for CLIPSeg"""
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
        
        self.dropout = getattr(config, 'attention_dropout', 0.0)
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

class CLIPSegMLP(nn.Cell):
    """MLP for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Dense(config.hidden_size, config.intermediate_size, has_bias=True)
        self.fc2 = nn.Dense(config.intermediate_size, config.hidden_size, has_bias=True)
        self.activation = quick_gelu
        self.dropout = mint.nn.Dropout(p=getattr(config, 'attention_dropout', 0.0))

    def construct(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class CLIPSegEncoderLayer(nn.Cell):
    """Transformer encoder layer for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.self_attn = CLIPSegAttention(config)
        self.layer_norm1 = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.mlp = CLIPSegMLP(config)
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

class CLIPSegTextEmbeddings(nn.Cell):
    """Text embeddings for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.expand_dims = ops.ExpandDims()

    def construct(self, input_ids):
        seq_length = input_ids.shape[-1]
        position_ids = ops.arange(seq_length).expand_dims(0)
        
        word_embeddings = self.token_embedding(input_ids)
        position_embeddings = self.position_embedding(position_ids)
        embeddings = word_embeddings + position_embeddings
        return embeddings

class CLIPSegTextEncoder(nn.Cell):
    """Text encoder for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = CLIPSegTextEmbeddings(config)
        self.encoder = nn.CellList([CLIPSegEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.final_layer_norm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, input_ids, attention_mask=None):
        hidden_states = self.embeddings(input_ids)
        
        if attention_mask is not None:
            attention_mask = ops.expand_dims(attention_mask, 1)
            attention_mask = ops.expand_dims(attention_mask, 1)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states, attention_mask)
        
        hidden_states = self.final_layer_norm(hidden_states)
        return hidden_states

class CLIPSegTextModel(PreTrainedModel):
    """CLIPSeg text model"""
    config_class = CLIPSegTextConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.text_model = CLIPSegTextEncoder(config)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None):
        text_outputs = self.text_model(input_ids, attention_mask)
        pooled_output = text_outputs[:, -1, :]
        return BaseModelOutputWithPooling(last_hidden_state=text_outputs, pooler_output=pooled_output)

class CLIPSegVisionEmbeddings(nn.Cell):
    """Vision embeddings for CLIPSeg (Patch Embedding)"""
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

class CLIPSegVisionEncoder(nn.Cell):
    """Vision encoder for CLIPSeg (ViT)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = CLIPSegVisionEmbeddings(config)
        self.encoder = nn.CellList([CLIPSegEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, pixel_values, output_hidden_states=False):
        hidden_states = self.embeddings(pixel_values)
        all_hidden_states = []
        
        for i, layer in enumerate(self.encoder):
            hidden_states = layer(hidden_states)
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
        
        hidden_states = self.post_layernorm(hidden_states)
        
        if output_hidden_states:
            return hidden_states, all_hidden_states
        return hidden_states

class CLIPSegVisionModel(PreTrainedModel):
    """CLIPSeg vision model"""
    config_class = CLIPSegVisionConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.vision_model = CLIPSegVisionEncoder(config)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, pixel_values, output_hidden_states=False):
        if output_hidden_states:
            vision_outputs, hidden_states = self.vision_model(pixel_values, output_hidden_states=True)
        else:
            vision_outputs = self.vision_model(pixel_values)
            hidden_states = None
        
        pooled_output = vision_outputs[:, 0, :]
        
        if output_hidden_states:
            return vision_outputs, pooled_output, hidden_states
        return BaseModelOutputWithPooling(last_hidden_state=vision_outputs, pooler_output=pooled_output)

class CLIPSegPreTrainedModel(PreTrainedModel):
    """Base class for CLIPSeg models"""
    config_class = CLIPSegConfig

class CLIPSegModel(CLIPSegPreTrainedModel):
    """Complete CLIPSeg model for zero-shot segmentation"""
    def __init__(self, config: CLIPSegConfig):
        super().__init__(config)
        
        if not isinstance(config.text_config, CLIPSegTextConfig):
            config.text_config = CLIPSegTextConfig(**config.text_config)
        if not isinstance(config.vision_config, CLIPSegVisionConfig):
            config.vision_config = CLIPSegVisionConfig(**config.vision_config)
        
        self.text_model = CLIPSegTextModel(config.text_config)
        self.vision_model = CLIPSegVisionModel(config.vision_config)
        
        self.text_projection = nn.Dense(config.text_config.hidden_size, config.projection_dim, has_bias=False)
        self.visual_projection = nn.Dense(config.vision_config.hidden_size, config.projection_dim, has_bias=False)
        
        self.logit_scale = Parameter(mnp.full((), config.logit_scale_init_value, dtype=mindspore.float32))
        
        # Simplified segmentation head
        self.segmentation_head = nn.SequentialCell([
            nn.Dense(config.projection_dim, config.reduce_dim, has_bias=True),
            nn.ReLU(),
            nn.Dense(config.reduce_dim, 1, has_bias=True)
        ])
        
        self.post_init()
        self.l2_normalize = ops.L2Normalize(axis=-1, epsilon=1e-12)
        self.matmul = ops.MatMul(transpose_b=True)
        self.sigmoid = ops.Sigmoid()

    def post_init(self):
        pass

    def construct(self, input_ids=None, pixel_values=None, attention_mask=None, return_segmentation=True):
        text_embeds = None
        image_embeds = None
        vision_outputs_out = None
        
        if input_ids is not None:
            text_outputs = self.text_model(input_ids, attention_mask)
            text_embeds = self.text_projection(text_outputs.pooler_output)
            text_embeds = self.l2_normalize(text_embeds)
        
        if pixel_values is not None:
            if return_segmentation:
                vision_outputs_out, pooled_output, hidden_states = self.vision_model(pixel_values, output_hidden_states=True)
            else:
                vision_outputs_obj = self.vision_model(pixel_values)
                pooled_output = vision_outputs_obj.pooler_output
            
            image_embeds = self.visual_projection(pooled_output)
            image_embeds = self.l2_normalize(image_embeds)
        
        # Segmentation logic (simplified)
        segmentation_logits = None
        if return_segmentation and text_embeds is not None and vision_outputs_out is not None:
            batch_size = vision_outputs_out.shape[0]
            num_patches = vision_outputs_out.shape[1] - 1
            
            # Get patch features (exclude CLS token)
            patch_features = vision_outputs_out[:, 1:, :]
            
            # Project to projection_dim
            patch_features = self.visual_projection(patch_features)
            
            # Condition on text embedding
            text_condition = ops.broadcast_to(text_embeds.expand_dims(1), (batch_size, num_patches, self.config.projection_dim))
            
            # Combine features
            combined_features = patch_features + text_condition
            
            # Apply segmentation head
            segmentation_logits = self.segmentation_head(combined_features).squeeze(-1)
            
            # Reshape to image dimensions
            patch_size = int(num_patches ** 0.5)
            segmentation_logits = segmentation_logits.view(batch_size, patch_size, patch_size)
        
        return CLIPSegImageSegmentationOutput(
            logits=segmentation_logits,
            conditional_embeddings=text_embeds
        )

__all__ = [
    "CLIPSegConfig",
    "CLIPSegTextConfig", 
    "CLIPSegVisionConfig",
    "CLIPSegPreTrainedModel",
    "CLIPSegModel",
    "CLIPSegTextModel",
    "CLIPSegVisionModel",
]
