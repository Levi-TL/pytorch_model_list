# Copyright 2022 CLIPSeg model - decoupled PyTorch version (simplified)
import math
from typing import Optional, Tuple, Union, List
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, CLIPSegOutput, CLIPSegImageSegmentationOutput,
    logging, quick_gelu
)
from configuration_clipseg import CLIPSegConfig, CLIPSegTextConfig, CLIPSegVisionConfig

logger = logging.get_logger(__name__)

class CLIPSegAttention(nn.Module):
    """Multi-head attention for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim)
        
        self.dropout = getattr(config, 'attention_dropout', 0.0)

    def forward(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output

class CLIPSegMLP(nn.Module):
    """MLP for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = quick_gelu
        self.dropout = nn.Dropout(getattr(config, 'attention_dropout', 0.0))

    def forward(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class CLIPSegEncoderLayer(nn.Module):
    """Transformer encoder layer for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.self_attn = CLIPSegAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = CLIPSegMLP(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class CLIPSegTextEmbeddings(nn.Module):
    """Text embeddings for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))

    def forward(self, input_ids):
        seq_length = input_ids.shape[-1]
        position_ids = self.position_ids[:, :seq_length]
        
        word_embeddings = self.token_embedding(input_ids)
        position_embeddings = self.position_embedding(position_ids)
        embeddings = word_embeddings + position_embeddings
        return embeddings

class CLIPSegTextEncoder(nn.Module):
    """Text encoder for CLIPSeg"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = CLIPSegTextEmbeddings(config)
        self.encoder = nn.ModuleList([CLIPSegEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.final_layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, input_ids, attention_mask=None):
        hidden_states = self.embeddings(input_ids)
        
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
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
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, input_ids, attention_mask=None):
        text_outputs = self.text_model(input_ids, attention_mask)
        pooled_output = text_outputs[:, -1, :]
        return BaseModelOutputWithPooling(last_hidden_state=text_outputs, pooler_output=pooled_output)

class CLIPSegVisionEmbeddings(nn.Module):
    """Vision embeddings for CLIPSeg (Patch Embedding)"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        
        self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(
            in_channels=config.num_channels,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False
        )
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)
        self.register_buffer("position_ids", torch.arange(self.num_positions).expand((1, -1)))

    def forward(self, pixel_values):
        batch_size = pixel_values.shape[0]
        patch_embeds = self.patch_embedding(pixel_values)
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)
        
        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        
        position_ids = self.position_ids[:, :embeddings.shape[1]]
        position_embeddings = self.position_embedding(position_ids)
        embeddings = embeddings + position_embeddings
        return embeddings

class CLIPSegVisionEncoder(nn.Module):
    """Vision encoder for CLIPSeg (ViT)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = CLIPSegVisionEmbeddings(config)
        self.encoder = nn.ModuleList([CLIPSegEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, pixel_values, output_hidden_states=False):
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
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def forward(self, pixel_values, output_hidden_states=False):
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
    
    def _init_weights(self, module):
        std = getattr(self.config, 'initializer_range', 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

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
        
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim, bias=False)
        self.visual_projection = nn.Linear(config.vision_config.hidden_size, config.projection_dim, bias=False)
        
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init_value))
        
        # Simplified segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Linear(config.projection_dim, config.reduce_dim),
            nn.ReLU(),
            nn.Linear(config.reduce_dim, 1)  # Output single channel for binary segmentation
        )
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, return_segmentation=True):
        text_embeds = None
        image_embeds = None
        vision_outputs = None
        
        if input_ids is not None:
            text_outputs = self.text_model(input_ids, attention_mask)
            text_embeds = self.text_projection(text_outputs.pooler_output)
            text_embeds = F.normalize(text_embeds, dim=-1)
        
        if pixel_values is not None:
            if return_segmentation:
                vision_outputs, pooled_output, hidden_states = self.vision_model(pixel_values, output_hidden_states=True)
            else:
                vision_outputs_obj = self.vision_model(pixel_values)
                pooled_output = vision_outputs_obj.pooler_output
            
            image_embeds = self.visual_projection(pooled_output)
            image_embeds = F.normalize(image_embeds, dim=-1)
        
        logits_per_image = None
        logits_per_text = None
        
        if text_embeds is not None and image_embeds is not None:
            logit_scale = self.logit_scale.exp()
            logits_per_image = logit_scale * torch.matmul(image_embeds, text_embeds.t())
            logits_per_text = logits_per_image.t()
        
        # Segmentation logic (simplified)
        segmentation_logits = None
        if return_segmentation and text_embeds is not None and vision_outputs is not None:
            # Use text embedding as condition for segmentation
            # Combine with patch features
            batch_size = vision_outputs.shape[0]
            num_patches = vision_outputs.shape[1] - 1  # Exclude CLS token
            
            # Get patch features (exclude CLS token)
            patch_features = vision_outputs[:, 1:, :]  # (batch, num_patches, hidden_size)
            
            # Project to projection_dim
            patch_features = self.visual_projection(patch_features)  # (batch, num_patches, projection_dim)
            
            # Condition on text embedding
            # Expand text_embeds to match patches
            text_condition = text_embeds.unsqueeze(1).expand(-1, num_patches, -1)  # (batch, num_patches, projection_dim)
            
            # Combine features (simple concatenation via addition)
            combined_features = patch_features + text_condition
            
            # Apply segmentation head
            segmentation_logits = self.segmentation_head(combined_features).squeeze(-1)  # (batch, num_patches)
            
            # Reshape to image dimensions
            patch_size = int(num_patches ** 0.5)
            segmentation_logits = segmentation_logits.view(batch_size, patch_size, patch_size)
            
            # Upsample to image size
            segmentation_logits = F.interpolate(
                segmentation_logits.unsqueeze(1), 
                size=(self.config.vision_config.image_size, self.config.vision_config.image_size),
                mode='bilinear',
                align_corners=False
            ).squeeze(1)
        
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
