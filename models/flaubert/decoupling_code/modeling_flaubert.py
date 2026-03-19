# Copyright 2019-present Flaubert model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutput,
    logging, gelu
)
from configuration_flaubert import FlaubertConfig

logger = logging.get_logger(__name__)

class FlaubertEmbeddings(nn.Module):
    """Construct the embeddings from word, position and language embeddings."""
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.emb_dim, padding_idx=config.pad_index)
        
        # Position embeddings
        if config.sinusoidal_embeddings:
            # Create sinusoidal embeddings
            position_embeddings = torch.zeros(config.max_position_embeddings, config.emb_dim)
            position = torch.arange(0, config.max_position_embeddings).unsqueeze(1).float()
            div_term = torch.exp(torch.arange(0, config.emb_dim, 2).float() * -(math.log(10000.0) / config.emb_dim))
            position_embeddings[:, 0::2] = torch.sin(position * div_term)
            position_embeddings[:, 1::2] = torch.cos(position * div_term)
            self.register_buffer("position_embeddings_sinusoidal", position_embeddings)
            self.position_embeddings = None
        else:
            self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.emb_dim)
            self.register_buffer("position_embeddings_sinusoidal", None)
        
        # Language embeddings for multilingual models
        if config.use_lang_emb:
            self.lang_embeddings = nn.Embedding(config.n_langs, config.emb_dim)
        else:
            self.lang_embeddings = None
        
        self.dropout = nn.Dropout(config.dropout)
        self.sinusoidal_embeddings = config.sinusoidal_embeddings

    def forward(self, input_ids, langs=None, position_ids=None):
        input_shape = input_ids.size()
        seq_length = input_shape[1]
        
        if position_ids is None:
            position_ids = torch.arange(seq_length, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand(input_shape)
        
        word_embeddings = self.word_embeddings(input_ids)
        
        # Position embeddings
        if self.sinusoidal_embeddings:
            position_embeddings = self.position_embeddings_sinusoidal[position_ids]
        else:
            position_embeddings = self.position_embeddings(position_ids)
        
        embeddings = word_embeddings + position_embeddings
        
        # Language embeddings
        if self.lang_embeddings is not None and langs is not None:
            lang_embeddings = self.lang_embeddings(langs)
            embeddings = embeddings + lang_embeddings
        
        embeddings = self.dropout(embeddings)
        return embeddings

class FlaubertMultiHeadAttention(nn.Module):
    """Multi-head attention for Flaubert."""
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_head
        self.dim = config.emb_dim
        self.dropout = nn.Dropout(config.attention_dropout)
        
        assert self.dim % self.n_heads == 0
        self.q_lin = nn.Linear(config.emb_dim, config.emb_dim)
        self.k_lin = nn.Linear(config.emb_dim, config.emb_dim)
        self.v_lin = nn.Linear(config.emb_dim, config.emb_dim)
        self.out_lin = nn.Linear(config.emb_dim, config.emb_dim)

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
            scores = scores + mask
        
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        
        context = torch.matmul(weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_length, dim)
        
        output = self.out_lin(context)
        return output

class FlaubertTransformerFFN(nn.Module):
    """Feed-forward network for Flaubert transformer."""
    def __init__(self, config):
        super().__init__()
        self.dropout = nn.Dropout(config.dropout)
        self.lin1 = nn.Linear(config.emb_dim, config.emb_dim * 4)
        self.lin2 = nn.Linear(config.emb_dim * 4, config.emb_dim)
        self.act = gelu if config.gelu_activation else F.relu

    def forward(self, input):
        x = self.lin1(input)
        x = self.act(x)
        x = self.lin2(x)
        x = self.dropout(x)
        return x

class FlaubertTransformerBlock(nn.Module):
    """Flaubert transformer block."""
    def __init__(self, config):
        super().__init__()
        self.attention = FlaubertMultiHeadAttention(config)
        self.ffn = FlaubertTransformerFFN(config)
        self.sa_layer_norm = nn.LayerNorm(config.emb_dim, eps=config.layer_norm_eps)
        self.output_layer_norm = nn.LayerNorm(config.emb_dim, eps=config.layer_norm_eps)
        self.pre_norm = config.pre_norm

    def forward(self, x, attn_mask=None):
        # Pre-norm or post-norm
        if self.pre_norm:
            # Pre-norm: LayerNorm -> Attention/FFN -> Residual
            attn_output = self.attention(self.sa_layer_norm(x), self.sa_layer_norm(x), self.sa_layer_norm(x), attn_mask)
            x = x + attn_output
            ffn_output = self.ffn(self.output_layer_norm(x))
            x = x + ffn_output
        else:
            # Post-norm: Attention/FFN -> Residual -> LayerNorm
            attn_output = self.attention(x, x, x, attn_mask)
            x = self.sa_layer_norm(x + attn_output)
            ffn_output = self.ffn(x)
            x = self.output_layer_norm(x + ffn_output)
        return x

class FlaubertTransformer(nn.Module):
    """Flaubert transformer."""
    def __init__(self, config):
        super().__init__()
        self.layer = nn.ModuleList([FlaubertTransformerBlock(config) for _ in range(config.n_layer)])
        self.layerdrop = config.layerdrop

    def forward(self, x, attn_mask=None, output_hidden_states=False):
        all_hidden_states = [] if output_hidden_states else None
        
        for layer in self.layer:
            if output_hidden_states:
                all_hidden_states.append(x)
            
            # LayerDrop during training
            if self.training and self.layerdrop > 0:
                dropout_probability = torch.rand([])
                if dropout_probability < self.layerdrop:
                    continue
            
            x = layer(x, attn_mask)
        
        if output_hidden_states:
            all_hidden_states.append(x)
        
        return x, all_hidden_states

class FlaubertModel(PreTrainedModel):
    """Flaubert base model"""
    config_class = FlaubertConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = FlaubertEmbeddings(config)
        self.transformer = FlaubertTransformer(config)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.init_std if hasattr(self.config, 'init_std') else 0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            if hasattr(self.config, 'embed_init_std'):
                module.weight.data.normal_(mean=0.0, std=self.config.embed_init_std)
            else:
                module.weight.data.normal_(mean=0.0, std=0.02)

    def forward(self, input_ids, langs=None, attention_mask=None, position_ids=None, output_hidden_states=False):
        embedding_output = self.embeddings(input_ids, langs, position_ids)
        
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        transformer_output, all_hidden_states = self.transformer(
            embedding_output,
            attn_mask=attention_mask,
            output_hidden_states=output_hidden_states
        )
        
        return BaseModelOutput(
            last_hidden_state=transformer_output,
            hidden_states=all_hidden_states,
        )

__all__ = [
    "FlaubertConfig",
    "FlaubertModel",
]
