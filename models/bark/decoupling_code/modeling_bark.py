# Copyright 2023 The Suno AI Authors and The HuggingFace Inc. team. All rights reserved.
"""BARK model - decoupled PyTorch version (simplified)"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from utils import (
        PreTrainedModel, PreTrainedConfig,
        BaseModelOutputWithPast, CausalLMOutputWithPast,
        ACT2FN, logging, GenerationMixin, GradientCheckpointingLayer
    )
    from configuration_bark import (
        BarkSubModelConfig, BarkSemanticConfig,
        BarkCoarseConfig, BarkFineConfig, BarkConfig
    )
except ImportError:
    from .utils import (
        PreTrainedModel, PreTrainedConfig,
        BaseModelOutputWithPast, CausalLMOutputWithPast,
        ACT2FN, logging, GenerationMixin, GradientCheckpointingLayer
    )
    from .configuration_bark import (
        BarkSubModelConfig, BarkSemanticConfig,
        BarkCoarseConfig, BarkFineConfig, BarkConfig
    )


logger = logging.get_logger(__name__)


class BarkSelfAttention(nn.Module):
    """Self-attention layer for Bark"""
    def __init__(self, config, is_causal=False, layer_idx=None):
        super().__init__()
        self.dropout = config.dropout
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.embed_dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.config = config

        self.att_proj = nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)

        self.is_causal = is_causal
        self.layer_idx = layer_idx
        if is_causal:
            block_size = config.block_size
            bias = torch.tril(torch.ones((block_size, block_size), dtype=torch.bool)).view(1, 1, block_size, block_size)
            self.register_buffer("bias", bias)

    def _split_heads(self, tensor, num_heads, attn_head_size):
        new_shape = tensor.size()[:-1] + (num_heads, attn_head_size)
        tensor = tensor.view(new_shape)
        return tensor.permute(0, 2, 1, 3)

    def _merge_heads(self, tensor, num_heads, attn_head_size):
        tensor = tensor.transpose(1, 2).contiguous()
        tensor = tensor.view(tensor.size()[:-2] + (num_heads * attn_head_size,))
        return tensor

    def _attn(self, query, key, value, attention_mask=None):
        attn_weights = torch.matmul(query, key.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))

        if self.is_causal:
            query_length, key_length = query.size(-2), key.size(-2)
            attn_weights = attn_weights.masked_fill(
                self.bias[:, :, key_length - query_length : key_length, :key_length] == 0,
                torch.finfo(attn_weights.dtype).min,
            )

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = attn_weights.to(value.dtype)
        attn_weights = self.attn_dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, value)
        return attn_output, attn_weights

    def forward(self, hidden_states, attention_mask=None):
        query, key, value = self.att_proj(hidden_states).split(self.embed_dim, dim=2)

        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        attn_output, attn_weights = self._attn(query, key, value, attention_mask)

        attn_output = self._merge_heads(attn_output, self.num_heads, self.head_dim)
        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)

        return attn_output


class BarkMLP(nn.Module):
    """MLP layer for Bark"""
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.dropout = config.dropout
        self.in_proj = nn.Linear(self.embed_dim, 4 * self.embed_dim, bias=config.bias)
        self.out_proj = nn.Linear(4 * self.embed_dim, self.embed_dim, bias=config.bias)
        self.dropout_layer = nn.Dropout(self.dropout)

    def forward(self, hidden_states):
        hidden_states = self.in_proj(hidden_states)
        hidden_states = F.gelu(hidden_states)
        hidden_states = self.out_proj(hidden_states)
        hidden_states = self.dropout_layer(hidden_states)
        return hidden_states


class BarkBlock(GradientCheckpointingLayer):
    """Transformer block for Bark"""
    def __init__(self, config, is_causal=False, layer_idx=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.attn = BarkSelfAttention(config, is_causal=is_causal, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(config.hidden_size, eps=1e-5)
        self.mlp = BarkMLP(config)

    def forward(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        hidden_states = self.attn(hidden_states, attention_mask=attention_mask)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class BarkPreTrainedModel(PreTrainedModel):
    """Base class for Bark models"""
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


class BarkModel(BarkPreTrainedModel):
    """Base Bark model (simplified - semantic sub-model only for testing)"""
    config_class = BarkSemanticConfig

    def __init__(self, config):
        super().__init__(config)
        self.embed_dim = config.hidden_size

        self.wte = nn.Embedding(config.input_vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.block_size, self.embed_dim)
        self.drop = nn.Dropout(config.dropout)

        self.h = nn.ModuleList([
            BarkBlock(config, is_causal=True, layer_idx=i)
            for i in range(config.num_layers)
        ])

        self.ln_f = nn.LayerNorm(self.embed_dim, eps=1e-5)
        self.lm_head = nn.Linear(self.embed_dim, config.output_vocab_size, bias=False)

        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = self.drop(hidden_states)

        for block in self.h:
            hidden_states = block(hidden_states, attention_mask)

        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        return CausalLMOutputWithPast(logits=logits)


class BarkSemanticModel(BarkModel):
    """Bark semantic model (text to semantic tokens)"""
    config_class = BarkSemanticConfig


class BarkCoarseModel(BarkModel):
    """Bark coarse acoustics model (semantic to coarse audio codes)"""
    config_class = BarkCoarseConfig


class BarkFineModel(BarkPreTrainedModel):
    """Bark fine acoustics model (coarse to fine audio codes) - simplified"""
    config_class = BarkFineConfig

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size

        self.wte = nn.Embedding(config.input_vocab_size, self.embed_dim)
        self.wpe = nn.Embedding(config.block_size, self.embed_dim)
        self.drop = nn.Dropout(config.dropout)

        self.h = nn.ModuleList([
            BarkBlock(config, is_causal=True, layer_idx=i)
            for i in range(config.num_layers)
        ])

        self.ln_f = nn.LayerNorm(self.embed_dim, eps=1e-5)
        # For fine model, output predicts codebooks
        self.lm_head = nn.Linear(self.embed_dim, config.output_vocab_size, bias=False)

        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids, attention_mask=None):
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        position_ids = torch.arange(0, seq_length, dtype=torch.long, device=device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = self.drop(hidden_states)

        for block in self.h:
            hidden_states = block(hidden_states, attention_mask)

        hidden_states = self.ln_f(hidden_states)
        logits = self.lm_head(hidden_states)

        return CausalLMOutputWithPast(logits=logits)


__all__ = [
    "BarkSubModelConfig",
    "BarkSemanticConfig",
    "BarkCoarseConfig",
    "BarkFineConfig",
    "BarkConfig",
    "BarkPreTrainedModel",
    "BarkModel",
    "BarkSemanticModel",
    "BarkCoarseModel",
    "BarkFineModel",
    "BarkSelfAttention",
    "BarkMLP",
    "BarkBlock",
]
