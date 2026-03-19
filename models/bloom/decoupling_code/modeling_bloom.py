# Copyright 2022 Bloom model - decoupled PyTorch version (simplified)
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from utils import (
        PreTrainedModel, PreTrainedConfig,
        BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions,
        logging
    )
    from configuration_bloom import BloomConfig
except ImportError:
    from .utils import (
        PreTrainedModel, PreTrainedConfig,
        BaseModelOutputWithPastAndCrossAttentions, CausalLMOutputWithCrossAttentions,
        logging
    )
    from .configuration_bloom import BloomConfig

logger = logging.get_logger(__name__)

def build_alibi_tensor(attention_mask, num_heads, dtype):
    """Build ALiBi (Attention with Linear Biases) tensor
    Reference: https://huggingface.co/papers/2108.12409
    """
    batch_size, seq_length = attention_mask.shape
    closest_power_of_2 = 2 ** math.floor(math.log2(num_heads))
    base = torch.tensor(
        2 ** (-(2 ** -(math.log2(closest_power_of_2) - 3))), device=attention_mask.device, dtype=torch.float32
    )
    powers = torch.arange(1, 1 + closest_power_of_2, device=attention_mask.device, dtype=torch.int32)
    slopes = torch.pow(base, powers)

    if closest_power_of_2 != num_heads:
        extra_base = torch.tensor(
            2 ** (-(2 ** -(math.log2(2 * closest_power_of_2) - 3))), device=attention_mask.device, dtype=torch.float32
        )
        num_remaining_heads = min(closest_power_of_2, num_heads - closest_power_of_2)
        extra_powers = torch.arange(1, 1 + 2 * num_remaining_heads, 2, device=attention_mask.device, dtype=torch.int32)
        slopes = torch.cat([slopes, torch.pow(extra_base, extra_powers)], dim=0)

    arange_tensor = ((attention_mask.cumsum(dim=-1) - 1) * attention_mask)[:, None, :]
    alibi = slopes[..., None] * arange_tensor
    return alibi.reshape(batch_size * num_heads, 1, seq_length).to(dtype)

def dropout_add(x, residual, prob, training):
    """Dropout and add residual"""
    out = F.dropout(x, p=prob, training=training)
    return residual + out

def bloom_gelu_forward(x):
    """Bloom's custom GELU activation (fast approximation)"""
    return x * 0.5 * (1.0 + torch.tanh(0.79788456 * x * (1 + 0.044715 * x * x)))

class BloomGelu(nn.Module):
    """Bloom GELU activation module"""
    def forward(self, x):
        return bloom_gelu_forward(x)

class BloomAttention(nn.Module):
    """Multi-head attention with ALiBi"""
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.n_head
        self.head_dim = self.hidden_size // self.num_heads
        self.split_size = self.hidden_size
        self.hidden_dropout = config.hidden_dropout
        
        self.query_key_value = nn.Linear(self.hidden_size, 3 * self.hidden_size, bias=True)
        self.dense = nn.Linear(self.hidden_size, self.hidden_size, bias=True)
        self.attention_dropout = nn.Dropout(config.attention_dropout)

    def forward(self, hidden_states, residual, attention_mask=None, alibi=None):
        batch_size, seq_length, _ = hidden_states.shape
        
        # Query, Key, Value projection
        qkv = self.query_key_value(hidden_states)
        query, key, value = qkv.split(self.split_size, dim=2)
        
        # Reshape for multi-head attention: (batch, heads, seq, head_dim)
        query = query.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Compute attention scores
        attn_weights = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        
        # Add ALiBi bias - reshape to match attn_weights: (batch, heads, seq, seq)
        if alibi is not None:
            # alibi shape: (batch * heads, 1, seq) -> (batch, heads, 1, seq)
            alibi_reshaped = alibi.view(batch_size, self.num_heads, 1, seq_length)
            # Broadcast to (batch, heads, seq, seq)
            attn_weights = attn_weights + alibi_reshaped
        
        # Add attention mask if provided
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
        attn_weights = self.attention_dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value)
        
        # Reshape back
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_length, self.hidden_size)
        attn_output = self.dense(attn_output)
        
        # Output with residual and dropout
        output = dropout_add(attn_output, residual, self.hidden_dropout, self.training)
        return output

class BloomMLP(nn.Module):
    """Feed-forward network"""
    def __init__(self, config):
        super().__init__()
        hidden_size = config.hidden_size
        self.dense_h_to_4h = nn.Linear(hidden_size, 4 * hidden_size, bias=True)
        self.dense_4h_to_h = nn.Linear(4 * hidden_size, hidden_size, bias=True)
        self.hidden_dropout = config.hidden_dropout
        self.gelu_impl = BloomGelu()

    def forward(self, hidden_states, residual):
        hidden_states = self.gelu_impl(self.dense_h_to_4h(hidden_states))
        hidden_states = self.dense_4h_to_h(hidden_states)
        output = dropout_add(hidden_states, residual, self.hidden_dropout, self.training)
        return output

class BloomBlock(nn.Module):
    """Bloom transformer block"""
    def __init__(self, config, layer_number):
        super().__init__()
        self.layer_number = layer_number
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.self_attention = BloomAttention(config)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mlp = BloomMLP(config)
        self.apply_residual_connection_post_layernorm = config.apply_residual_connection_post_layernorm

    def forward(self, hidden_states, attention_mask=None, alibi=None):
        # Self-attention
        if self.apply_residual_connection_post_layernorm:
            residual = hidden_states
            layernorm_output = self.input_layernorm(hidden_states)
        else:
            layernorm_output = self.input_layernorm(hidden_states)
            residual = hidden_states
        
        attention_output = self.self_attention(layernorm_output, residual, attention_mask, alibi)
        
        # MLP
        if self.apply_residual_connection_post_layernorm:
            residual = attention_output
            layernorm_output = self.post_attention_layernorm(attention_output)
        else:
            layernorm_output = self.post_attention_layernorm(attention_output)
            residual = attention_output
        
        output = self.mlp(layernorm_output, residual)
        return output

class BloomPreTrainedModel(PreTrainedModel):
    """Base class for Bloom models"""
    config_class = BloomConfig
    base_model_prefix = "transformer"

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

class BloomModel(BloomPreTrainedModel):
    """Bloom base model"""
    def __init__(self, config):
        super().__init__(config)
        self.embed_dim = config.hidden_size
        self.num_heads = config.n_head
        
        # Word embeddings
        self.word_embeddings = nn.Embedding(config.vocab_size, self.embed_dim, padding_idx=config.pad_token_id)
        self.word_embeddings_layernorm = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        
        # Transformer layers
        self.h = nn.ModuleList([BloomBlock(config, i) for i in range(config.n_layer)])
        
        # Final layer norm
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        
        # Gradient checkpointing
        self.gradient_checkpointing = False
        
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=None):
        batch_size, seq_length = input_ids.shape
        
        # Embeddings
        inputs_embeds = self.word_embeddings(input_ids)
        hidden_states = self.word_embeddings_layernorm(inputs_embeds)
        
        # Build ALiBi tensor
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_length), device=input_ids.device)
        alibi = build_alibi_tensor(attention_mask, self.num_heads, hidden_states.dtype)
        
        # Convert attention mask to bias
        if attention_mask is not None:
            attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
        
        # Transformer layers
        for block in self.h:
            hidden_states = block(hidden_states, attention_mask, alibi)
        
        # Final layer norm
        hidden_states = self.ln_f(hidden_states)
        
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=None,
        )

class BloomForCausalLM(BloomPreTrainedModel):
    """Bloom for causal language modeling"""
    def __init__(self, config):
        super().__init__(config)
        self.transformer = BloomModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def post_init(self):
        self.apply(self._init_weights)

    def forward(self, input_ids, attention_mask=None, labels=None, past_key_values=None, use_cache=None):
        transformer_outputs = self.transformer(
            input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return CausalLMOutputWithCrossAttentions(
            loss=loss,
            logits=lm_logits,
            past_key_values=transformer_outputs.past_key_values,
        )

__all__ = [
    "BloomConfig",
    "BloomPreTrainedModel",
    "BloomModel",
    "BloomForCausalLM",
    "BloomAttention",
    "BloomMLP",
    "BloomBlock",
]
