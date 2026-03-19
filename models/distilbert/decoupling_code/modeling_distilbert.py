# Copyright 2019 DistilBERT model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutput,
    logging, gelu
)
from configuration_distilbert import DistilBertConfig

logger = logging.get_logger(__name__)

class Embeddings(nn.Module):
    """Construct the embeddings from word and position embeddings."""
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.dim, padding_idx=0)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.dim)
        self.dropout = nn.Dropout(config.dropout)
        
        self.LayerNorm = nn.LayerNorm(config.dim, eps=1e-12)

    def forward(self, input_ids):
        seq_length = input_ids.size(1)
        position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
        position_ids = position_ids.unsqueeze(0).expand_as(input_ids)
        
        word_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        
        embeddings = word_embeddings + position_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention for DistilBERT."""
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.dim = config.dim
        self.dropout = nn.Dropout(config.attention_dropout)
        
        assert self.dim % self.n_heads == 0
        self.q_lin = nn.Linear(config.dim, config.dim)
        self.k_lin = nn.Linear(config.dim, config.dim)
        self.v_lin = nn.Linear(config.dim, config.dim)
        self.out_lin = nn.Linear(config.dim, config.dim)

    def forward(self, query, key, value, mask=None):
        batch_size, seq_length, dim = query.size()
        assert dim == self.dim
        
        dim_per_head = self.dim // self.n_heads
        
        # Linear projections
        q = self.q_lin(query).view(batch_size, seq_length, self.n_heads, dim_per_head).transpose(1, 2)
        k = self.k_lin(key).view(batch_size, seq_length, self.n_heads, dim_per_head).transpose(1, 2)
        v = self.v_lin(value).view(batch_size, seq_length, self.n_heads, dim_per_head).transpose(1, 2)
        
        # Attention scores
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(dim_per_head)
        
        if mask is not None:
            # mask shape: (bs, seq_length, 1) -> need to expand properly
            if mask.dim() == 3:
                mask = mask.unsqueeze(1)  # (bs, 1, seq_length, 1)
                mask = mask.expand(batch_size, 1, seq_length, seq_length)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_length, dim)
        
        output = self.out_lin(context)
        return output

class FFN(nn.Module):
    """Feed-forward network."""
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.lin1 = nn.Linear(config.dim, config.hidden_dim)
        self.lin2 = nn.Linear(config.hidden_dim, config.dim)
        self.activation = gelu
        
        self.LayerNorm = nn.LayerNorm(config.dim, eps=1e-12)

    def forward(self, input):
        x = self.lin1(input)
        x = self.activation(x)
        x = self.lin2(x)
        x = self.dropout(x)
        x = self.LayerNorm(x + input)
        return x

class TransformerBlock(nn.Module):
    """Single transformer block."""
    def __init__(self, config):
        super().__init__()
        self.attention = MultiHeadSelfAttention(config)
        self.sa_layer_norm = nn.LayerNorm(config.dim, eps=1e-12)
        self.ffn = FFN(config)

    def forward(self, x, attn_mask=None):
        # Self-attention with residual
        sa_output = self.attention(x, x, x, mask=attn_mask)
        sa_output = self.sa_layer_norm(sa_output + x)
        
        # FFN with residual
        ffn_output = self.ffn(sa_output)
        return ffn_output

class Transformer(nn.Module):
    """Transformer encoder."""
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])

    def forward(self, x, attn_mask=None, output_hidden_states=False):
        all_hidden_states = [] if output_hidden_states else None
        
        hidden_state = x
        for layer in self.layer:
            if output_hidden_states:
                all_hidden_states.append(hidden_state)
            hidden_state = layer(hidden_state, attn_mask)
        
        if output_hidden_states:
            all_hidden_states.append(hidden_state)
        
        return hidden_state, all_hidden_states

class DistilBertModel(PreTrainedModel):
    """DistilBERT base model"""
    config_class = DistilBertConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = Embeddings(config)
        self.transformer = Transformer(config)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def forward(self, input_ids, attention_mask=None, output_hidden_states=False):
        embeddings = self.embeddings(input_ids)
        
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(2)
        
        transformer_output, all_hidden_states = self.transformer(
            embeddings, 
            attn_mask=attention_mask,
            output_hidden_states=output_hidden_states
        )
        
        return BaseModelOutput(
            last_hidden_state=transformer_output,
            hidden_states=all_hidden_states,
        )

__all__ = [
    "DistilBertConfig",
    "DistilBertModel",
]
