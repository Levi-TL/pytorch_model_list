# Copyright 2023 CLAP model - decoupled PyTorch version (simplified)
import math
from typing import Optional, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, ClapOutput,
    logging, gelu, relu
)
from configuration_clap import ClapConfig, ClapTextConfig, ClapAudioConfig

logger = logging.get_logger(__name__)

class ClapAttention(nn.Module):
    """Multi-head attention for CLAP"""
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
        
        self.dropout = getattr(config, 'attention_probs_dropout_prob', 
                              getattr(config, 'attention_dropout', 0.0))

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

class ClapMLP(nn.Module):
    """MLP for CLAP"""
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        
        if config.hidden_act == "gelu":
            self.activation = gelu
        elif config.hidden_act == "relu":
            self.activation = relu
        else:
            self.activation = gelu
        
        self.dropout = nn.Dropout(getattr(config, 'hidden_dropout_prob', 0.0))

    def forward(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class ClapEncoderLayer(nn.Module):
    """Transformer encoder layer for CLAP"""
    def __init__(self, config):
        super().__init__()
        self.self_attn = ClapAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = ClapMLP(config)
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

class ClapTextEmbeddings(nn.Module):
    """Text embeddings for CLAP (BERT-style)"""
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        self.LayerNorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        self.register_buffer("position_ids", torch.arange(config.max_position_embeddings).expand((1, -1)))

    def forward(self, input_ids, token_type_ids=None):
        seq_length = input_ids.shape[1]
        position_ids = self.position_ids[:, :seq_length]
        
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)
        
        word_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeddings + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class ClapTextEncoder(nn.Module):
    """Text encoder for CLAP (BERT-style)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = ClapTextEmbeddings(config)
        self.encoder = nn.ModuleList([ClapEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        hidden_states = self.embeddings(input_ids, token_type_ids)
        
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states, attention_mask)
        
        return hidden_states

class ClapTextModel(PreTrainedModel):
    """CLAP text model"""
    config_class = ClapTextConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.text_model = ClapTextEncoder(config)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = getattr(self.config, 'initializer_range', 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, input_ids, token_type_ids=None, attention_mask=None):
        text_outputs = self.text_model(input_ids, token_type_ids, attention_mask)
        # Take the [CLS] token representation (first token)
        pooled_output = text_outputs[:, 0, :]
        return BaseModelOutputWithPooling(last_hidden_state=text_outputs, pooler_output=pooled_output)

class ClapAudioEmbeddings(nn.Module):
    """Audio embeddings for CLAP (spectrogram as image)"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_mel_bins = config.num_mel_bins
        self.patch_size = config.patch_size
        
        self.class_embedding = nn.Parameter(torch.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(
            in_channels=1,  # Single channel spectrogram
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            bias=False
        )
        # Assume input spectrogram is (batch, 1, time, num_mel_bins)
        # After patch embedding, we get patches
        self.position_embedding = nn.Embedding(1000, self.embed_dim)  # Max 1000 positions
        self.register_buffer("position_ids", torch.arange(1000).expand((1, -1)))

    def forward(self, input_features):
        # input_features: (batch, 1, time_frames, num_mel_bins)
        batch_size = input_features.shape[0]
        
        patch_embeds = self.patch_embedding(input_features)  # (batch, embed_dim, time', mel')
        patch_embeds = patch_embeds.flatten(2).transpose(1, 2)  # (batch, num_patches, embed_dim)
        
        class_embeds = self.class_embedding.expand(batch_size, 1, -1)
        embeddings = torch.cat([class_embeds, patch_embeds], dim=1)
        
        position_ids = self.position_ids[:, :embeddings.shape[1]]
        position_embeddings = self.position_embedding(position_ids)
        embeddings = embeddings + position_embeddings
        return embeddings

class ClapAudioEncoder(nn.Module):
    """Audio encoder for CLAP (ViT-style)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = ClapAudioEmbeddings(config)
        self.encoder = nn.ModuleList([ClapEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, input_features):
        hidden_states = self.embeddings(input_features)
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states)
        
        hidden_states = self.post_layernorm(hidden_states)
        return hidden_states

class ClapAudioModel(PreTrainedModel):
    """CLAP audio model"""
    config_class = ClapAudioConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.audio_model = ClapAudioEncoder(config)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = getattr(self.config, 'initializer_range', 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def forward(self, input_features):
        audio_outputs = self.audio_model(input_features)
        # Take the [CLS] token representation (first token)
        pooled_output = audio_outputs[:, 0, :]
        return BaseModelOutputWithPooling(last_hidden_state=audio_outputs, pooler_output=pooled_output)

class ClapPreTrainedModel(PreTrainedModel):
    """Base class for CLAP models"""
    config_class = ClapConfig
    
    def _init_weights(self, module):
        std = getattr(self.config, 'initializer_range', 0.02)
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

class ClapModel(ClapPreTrainedModel):
    """Complete CLAP model (audio-text contrastive)"""
    def __init__(self, config: ClapConfig):
        super().__init__(config)
        
        if not isinstance(config.text_config, ClapTextConfig):
            config.text_config = ClapTextConfig(**config.text_config)
        if not isinstance(config.audio_config, ClapAudioConfig):
            config.audio_config = ClapAudioConfig(**config.audio_config)
        
        self.text_model = ClapTextModel(config.text_config)
        self.audio_model = ClapAudioModel(config.audio_config)
        
        self.text_projection = nn.Linear(config.text_config.hidden_size, config.projection_dim, bias=False)
        self.audio_projection = nn.Linear(config.audio_config.hidden_size, config.projection_dim, bias=False)
        
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init_value))
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids=None, input_features=None, token_type_ids=None, attention_mask=None):
        text_embeds = None
        audio_embeds = None
        
        if input_ids is not None:
            text_outputs = self.text_model(input_ids, token_type_ids, attention_mask)
            text_embeds = self.text_projection(text_outputs.pooler_output)
            text_embeds = F.normalize(text_embeds, dim=-1)
        
        if input_features is not None:
            audio_outputs = self.audio_model(input_features)
            audio_embeds = self.audio_projection(audio_outputs.pooler_output)
            audio_embeds = F.normalize(audio_embeds, dim=-1)
        
        logits_per_audio = None
        logits_per_text = None
        
        if text_embeds is not None and audio_embeds is not None:
            logit_scale = self.logit_scale.exp()
            logits_per_audio = logit_scale * torch.matmul(audio_embeds, text_embeds.t())
            logits_per_text = logits_per_audio.t()
        
        return ClapOutput(
            logits_per_audio=logits_per_audio,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            audio_embeds=audio_embeds
        )

__all__ = [
    "ClapConfig",
    "ClapTextConfig", 
    "ClapAudioConfig",
    "ClapPreTrainedModel",
    "ClapModel",
    "ClapTextModel",
    "ClapAudioModel",
]
