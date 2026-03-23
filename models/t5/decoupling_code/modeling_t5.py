# Copyright 2020 T5 model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    Seq2SeqModelOutput,
    logging
)
from configuration_t5 import T5Config

logger = logging.get_logger(__name__)

class T5LayerNorm(nn.Module):
    """T5 Layer Norm - no bias"""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states

class T5Attention(nn.Module):
    """T5 Attention with relative position bias"""
    def __init__(self, config, has_relative_attention_bias=False):
        super().__init__()
        self.is_decoder = config.is_decoder
        self.has_relative_attention_bias = has_relative_attention_bias
        
        self.d_model = config.d_model
        self.d_kv = config.d_kv
        self.n_heads = config.num_heads
        self.dropout = config.dropout_rate
        
        self.q = nn.Linear(self.d_model, self.n_heads * self.d_kv, bias=False)
        self.k = nn.Linear(self.d_model, self.n_heads * self.d_kv, bias=False)
        self.v = nn.Linear(self.d_model, self.n_heads * self.d_kv, bias=False)
        self.o = nn.Linear(self.n_heads * self.d_kv, self.d_model, bias=False)
        
        if self.has_relative_attention_bias:
            self.relative_attention_num_buckets = config.relative_attention_num_buckets
            self.relative_attention_max_distance = config.relative_attention_max_distance
            self.relative_attention_bias = nn.Embedding(self.relative_attention_num_buckets, self.n_heads)

    def forward(self, hidden_states, mask=None, key_value_states=None, position_bias=None):
        batch_size, seq_length = hidden_states.shape[:2]
        
        # Project to q, k, v
        query_states = self.q(hidden_states).view(batch_size, seq_length, self.n_heads, self.d_kv).transpose(1, 2)
        
        if key_value_states is None:
            # Self-attention
            key_states = self.k(hidden_states).view(batch_size, seq_length, self.n_heads, self.d_kv).transpose(1, 2)
            value_states = self.v(hidden_states).view(batch_size, seq_length, self.n_heads, self.d_kv).transpose(1, 2)
        else:
            # Cross-attention
            key_states = self.k(key_value_states).view(batch_size, -1, self.n_heads, self.d_kv).transpose(1, 2)
            value_states = self.v(key_value_states).view(batch_size, -1, self.n_heads, self.d_kv).transpose(1, 2)
        
        # Calculate attention scores
        scores = torch.matmul(query_states, key_states.transpose(-1, -2))
        
        if position_bias is not None:
            scores += position_bias
        
        if mask is not None:
            scores += mask
        
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = F.dropout(attn_weights, p=self.dropout, training=self.training)
        
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, self.d_model)
        attn_output = self.o(attn_output)
        
        return attn_output

class T5DenseActDense(nn.Module):
    """T5 FFN with ReLU activation"""
    def __init__(self, config):
        super().__init__()
        self.wi = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.wo = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout_rate)
        self.act = F.relu

    def forward(self, hidden_states):
        hidden_states = self.wi(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.wo(hidden_states)
        return hidden_states

class T5Block(nn.Module):
    """T5 Block"""
    def __init__(self, config, has_relative_attention_bias=False):
        super().__init__()
        self.is_decoder = config.is_decoder
        
        self.layer = nn.ModuleList()
        self.layer.append(nn.ModuleDict({
            "ln": T5LayerNorm(config.d_model, eps=config.layer_norm_epsilon),
            "SelfAttention": T5Attention(config, has_relative_attention_bias=has_relative_attention_bias),
            "dropout": nn.Dropout(config.dropout_rate),
        }))
        
        if self.is_decoder:
            self.layer.append(nn.ModuleDict({
                "ln": T5LayerNorm(config.d_model, eps=config.layer_norm_epsilon),
                "EncDecAttention": T5Attention(config, has_relative_attention_bias=False),
                "dropout": nn.Dropout(config.dropout_rate),
            }))
        
        self.layer.append(nn.ModuleDict({
            "ln": T5LayerNorm(config.d_model, eps=config.layer_norm_epsilon),
            "DenseActDense": T5DenseActDense(config),
            "dropout": nn.Dropout(config.dropout_rate),
        }))

    def forward(self, hidden_states, attention_mask=None, encoder_hidden_states=None, encoder_attention_mask=None):
        # Self-attention
        normed_hidden_states = self.layer[0]["ln"](hidden_states)
        attention_output = self.layer[0]["SelfAttention"](normed_hidden_states, mask=attention_mask)
        hidden_states = hidden_states + self.layer[0]["dropout"](attention_output)
        
        # Cross-attention (if decoder)
        if self.is_decoder and encoder_hidden_states is not None:
            normed_hidden_states = self.layer[1]["ln"](hidden_states)
            attention_output = self.layer[1]["EncDecAttention"](
                normed_hidden_states, key_value_states=encoder_hidden_states, mask=encoder_attention_mask
            )
            hidden_states = hidden_states + self.layer[1]["dropout"](attention_output)
        
        # FFN
        ffn_layer_idx = 2 if self.is_decoder and encoder_hidden_states is not None else 1
        normed_hidden_states = self.layer[ffn_layer_idx]["ln"](hidden_states)
        ffn_output = self.layer[ffn_layer_idx]["DenseActDense"](normed_hidden_states)
        hidden_states = hidden_states + self.layer[ffn_layer_idx]["dropout"](ffn_output)
        
        return hidden_states

class T5Encoder(nn.Module):
    """T5 Encoder"""
    def __init__(self, config):
        super().__init__()
        self.block = nn.ModuleList([
            T5Block(config, has_relative_attention_bias=(i == 0)) 
            for i in range(config.num_layers)
        ])
        self.final_layer_norm = T5LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states, attention_mask=None, output_hidden_states=False):
        all_hidden_states = [] if output_hidden_states else None
        
        for block in self.block:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            hidden_states = block(hidden_states, attention_mask=attention_mask)
        
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)
        
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        
        return hidden_states, all_hidden_states

class T5Decoder(nn.Module):
    """T5 Decoder"""
    def __init__(self, config):
        super().__init__()
        config.is_decoder = True
        self.block = nn.ModuleList([
            T5Block(config, has_relative_attention_bias=(i == 0))
            for i in range(config.num_decoder_layers)
        ])
        self.final_layer_norm = T5LayerNorm(config.d_model, eps=config.layer_norm_epsilon)
        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, hidden_states, encoder_hidden_states=None, attention_mask=None, 
                encoder_attention_mask=None, output_hidden_states=False):
        all_hidden_states = [] if output_hidden_states else None
        
        for block in self.block:
            if output_hidden_states:
                all_hidden_states.append(hidden_states)
            hidden_states = block(
                hidden_states, 
                attention_mask=attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask
            )
        
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)
        
        if output_hidden_states:
            all_hidden_states.append(hidden_states)
        
        return hidden_states, all_hidden_states

class T5Model(PreTrainedModel):
    """T5 base model (encoder-decoder)"""
    config_class = T5Config
    
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        
        self.shared = nn.Embedding(config.vocab_size, config.d_model)
        self.encoder = T5Encoder(config)
        self.decoder = T5Decoder(config)
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_factor * 1.0)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_factor * 1.0)

    def forward(self, input_ids, decoder_input_ids=None, attention_mask=None, decoder_attention_mask=None,
                encoder_outputs=None, output_hidden_states=False):
        # Encode
        if encoder_outputs is None:
            encoder_hidden_states = self.shared(input_ids)
            encoder_output, encoder_all_hidden_states = self.encoder(
                encoder_hidden_states, 
                attention_mask=attention_mask,
                output_hidden_states=output_hidden_states
            )
        else:
            encoder_output = encoder_outputs
            encoder_all_hidden_states = None
        
        # Decode
        if decoder_input_ids is None:
            decoder_input_ids = input_ids  # For simplicity
        
        decoder_hidden_states = self.shared(decoder_input_ids)
        decoder_output, decoder_all_hidden_states = self.decoder(
            decoder_hidden_states,
            encoder_hidden_states=encoder_output,
            attention_mask=decoder_attention_mask,
            encoder_attention_mask=attention_mask,
            output_hidden_states=output_hidden_states
        )
        
        return Seq2SeqModelOutput(
            last_hidden_state=decoder_output,
            encoder_last_hidden_state=encoder_output,
            encoder_hidden_states=encoder_all_hidden_states,
            decoder_hidden_states=decoder_all_hidden_states,
        )

__all__ = [
    "T5Config",
    "T5Model",
]
