# Copyright 2021 Blenderbot model - simplified
try:
    from utils import PreTrainedModel, Seq2SeqLMOutput
    from configuration_blenderbot import BlenderbotConfig
except ImportError:
    from .utils import PreTrainedModel, Seq2SeqLMOutput
    from .configuration_blenderbot import BlenderbotConfig

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class BlenderbotAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0, bias=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(self, query, key, value, attention_mask=None):
        bsz, tgt_len, _ = query.size()
        
        q = self.q_proj(query).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, tgt_len, self.embed_dim)
        return self.out_proj(attn_output)

class BlenderbotEncoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = BlenderbotAttention(config.d_model, config.encoder_attention_heads, config.dropout)
        self.self_attn_layer_norm = nn.LayerNorm(config.d_model)
        self.fc1 = nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = nn.Linear(config.encoder_ffn_dim, config.d_model)
        self.final_layer_norm = nn.LayerNorm(config.d_model)
        self.dropout = config.dropout

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, hidden_states, hidden_states, attention_mask)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = F.gelu(self.fc1(hidden_states))
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states
        return hidden_states

class BlenderbotEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model, padding_idx=config.pad_token_id)
        self.embed_positions = nn.Embedding(config.max_position_embeddings, config.d_model)
        self.layers = nn.ModuleList([BlenderbotEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm(config.d_model)
        self.dropout = config.dropout

    def forward(self, input_ids, attention_mask=None):
        inputs_embeds = self.embed_tokens(input_ids) * self.embed_scale
        positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
        embed_pos = self.embed_positions(positions)
        hidden_states = F.dropout(inputs_embeds + embed_pos, p=self.dropout, training=self.training)
        
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        return self.layer_norm(hidden_states)

class BlenderbotModel(PreTrainedModel):
    config_class = BlenderbotConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.encoder = BlenderbotEncoder(config)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, input_ids, attention_mask=None):
        encoder_outputs = self.encoder(input_ids, attention_mask)
        logits = self.lm_head(encoder_outputs)
        return Seq2SeqLMOutput(logits=logits)

class BlenderbotForConditionalGeneration(BlenderbotModel):
    """Simplified conditional generation model"""
    pass

__all__ = ["BlenderbotConfig", "BlenderbotModel", "BlenderbotForConditionalGeneration"]
