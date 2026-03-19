# Copyright 2023 CLVP model - decoupled PyTorch version (simplified)
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, ClvpOutput,
    logging, gelu, rotate_half, apply_rotary_pos_emb
)
from configuration_clvp import ClvpConfig, ClvpEncoderConfig

logger = logging.get_logger(__name__)

class ClvpAttention(nn.Module):
    """Multi-head attention with optional RoPE for CLVP"""
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=config.use_attention_bias)
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=config.use_attention_bias)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=config.use_attention_bias)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=config.use_attention_bias)
        
        self.dropout = nn.Dropout(config.attention_dropout)
        self.use_rotary = config.use_rotary_embedding
        
        if self.use_rotary:
            # Rotary embeddings
            inv_freq = 1.0 / (10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            self.register_buffer("inv_freq", inv_freq)

    def forward(self, hidden_states, position_ids=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Apply RoPE if enabled
        if self.use_rotary and position_ids is not None:
            # Create cos/sin for rotary embeddings
            inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
            position_ids_expanded = position_ids[:, None, :].float()
            freqs = torch.bmm(inv_freq_expanded, position_ids_expanded).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
            
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        
        attn_weights = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output

class ClvpMLP(nn.Module):
    """MLP for CLVP"""
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size)
        self.activation = gelu
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class ClvpEncoderLayer(nn.Module):
    """Transformer encoder layer for CLVP"""
    def __init__(self, config):
        super().__init__()
        self.self_attn = ClvpAttention(config)
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.mlp = ClvpMLP(config)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)

    def forward(self, hidden_states, position_ids=None):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(hidden_states, position_ids=position_ids)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class ClvpEncoder(PreTrainedModel):
    """CLVP text or speech encoder"""
    config_class = ClvpEncoderConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.encoder = nn.ModuleList([ClvpEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.projection = nn.Linear(config.hidden_size, config.projection_dim, bias=False)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = 0.02 * self.config.initializer_factor
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)

    def forward(self, input_ids, position_ids=None):
        hidden_states = self.embeddings(input_ids)
        
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states, position_ids=position_ids)
        
        hidden_states = self.layer_norm(hidden_states)
        
        # Pool based on summary_type
        if self.config.summary_type == "mean":
            pooled = hidden_states.mean(dim=1)
        elif self.config.summary_type == "last":
            pooled = hidden_states[:, -1, :]
        elif self.config.summary_type == "first":
            pooled = hidden_states[:, 0, :]
        else:
            pooled = hidden_states.mean(dim=1)
        
        # Project to projection_dim
        pooled = self.projection(pooled)
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=pooled
        )

class ClvpPreTrainedModel(PreTrainedModel):
    """Base class for CLVP models"""
    config_class = ClvpConfig

class ClvpModel(ClvpPreTrainedModel):
    """Complete CLVP model for text-to-speech synthesis"""
    def __init__(self, config: ClvpConfig):
        super().__init__(config)
        
        if not isinstance(config.text_config, ClvpEncoderConfig):
            config.text_config = ClvpEncoderConfig(**config.text_config)
        if not isinstance(config.speech_config, ClvpEncoderConfig):
            config.speech_config = ClvpEncoderConfig(**config.speech_config)
        
        self.text_encoder = ClvpEncoder(config.text_config)
        self.speech_encoder = ClvpEncoder(config.speech_config)
        
        self.logit_scale = nn.Parameter(torch.tensor(config.logit_scale_init_value))
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        std = 0.02
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()

    def forward(self, input_ids=None, speech_ids=None):
        text_embeds = None
        speech_embeds = None
        
        if input_ids is not None:
            text_outputs = self.text_encoder(input_ids)
            text_embeds = text_outputs.pooler_output
            text_embeds = F.normalize(text_embeds, dim=-1)
        
        if speech_ids is not None:
            speech_outputs = self.speech_encoder(speech_ids)
            speech_embeds = speech_outputs.pooler_output
            speech_embeds = F.normalize(speech_embeds, dim=-1)
        
        logits_per_text = None
        logits_per_speech = None
        
        if text_embeds is not None and speech_embeds is not None:
            logit_scale = self.logit_scale.exp()
            logits_per_speech = logit_scale * torch.matmul(speech_embeds, text_embeds.t())
            logits_per_text = logits_per_speech.t()
        
        return ClvpOutput(
            logits_per_text=logits_per_text,
            logits_per_speech=logits_per_speech,
            text_embeds=text_embeds,
            speech_embeds=speech_embeds
        )

__all__ = [
    "ClvpConfig",
    "ClvpEncoderConfig",
    "ClvpPreTrainedModel",
    "ClvpModel",
    "ClvpEncoder",
]
