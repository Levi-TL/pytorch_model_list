# Copyright 2022 CodeGen model - decoupled PyTorch version (simplified)
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPast, CausalLMOutputWithPast,
    logging, gelu_new
)
from configuration_codegen import CodeGenConfig

logger = logging.get_logger(__name__)

def create_sinusoidal_positions(num_pos: int, dim: int) -> torch.Tensor:
    """Create sinusoidal position embeddings for RoPE"""
    inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
    sinusoid_inp = torch.einsum("i , j -> i j", torch.arange(num_pos, dtype=torch.float32), inv_freq)
    return torch.cat((torch.sin(sinusoid_inp), torch.cos(sinusoid_inp)), dim=1)

def rotate_every_two(x: torch.Tensor) -> torch.Tensor:
    """Rotate every two dimensions"""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    x_rot = torch.stack((-x2, x1), dim=-1)
    return x_rot.flatten(-2)

def apply_rotary_pos_emb(tensor: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor, rotary_dim: int = None) -> torch.Tensor:
    """Apply rotary position embeddings"""
    # tensor shape: (batch, heads, seq, head_dim)
    # sin/cos shape: (batch, seq, rotary_dim/2) after expansion
    
    batch, heads, seq, head_dim = tensor.shape
    
    # If rotary_dim specified, only apply to first rotary_dim dimensions
    if rotary_dim is not None and rotary_dim < head_dim:
        tensor_rot = tensor[..., :rotary_dim]
        tensor_pass = tensor[..., rotary_dim:]
    else:
        tensor_rot = tensor
        tensor_pass = None
    
    # Ensure sin/cos have the right shape
    # sin/cos come in as (batch, seq, rotary_dim/2), need to expand to (batch, 1, seq, rotary_dim)
    if sin.dim() == 3:
        sin = sin.unsqueeze(1)  # (batch, 1, seq, rotary_dim/2)
        cos = cos.unsqueeze(1)
    
    # Expand sin/cos by repeating each element twice
    rotary_half = sin.shape[-1]
    sin_expanded = torch.zeros(batch, 1, seq, rotary_half * 2, device=tensor.device, dtype=tensor.dtype)
    cos_expanded = torch.zeros(batch, 1, seq, rotary_half * 2, device=tensor.device, dtype=tensor.dtype)
    
    for i in range(rotary_half):
        sin_expanded[..., 2*i] = sin[..., i]
        sin_expanded[..., 2*i+1] = sin[..., i]
        cos_expanded[..., 2*i] = cos[..., i]
        cos_expanded[..., 2*i+1] = cos[..., i]
    
    # Expand to match heads dimension
    sin_expanded = sin_expanded.expand(batch, heads, seq, rotary_half * 2)
    cos_expanded = cos_expanded.expand(batch, heads, seq, rotary_half * 2)
    
    # Apply rotary
    tensor_rotated = (tensor_rot * cos_expanded) + (rotate_every_two(tensor_rot) * sin_expanded)
    
    # Concatenate with pass-through part if needed
    if tensor_pass is not None:
        return torch.cat([tensor_rotated, tensor_pass], dim=-1)
    return tensor_rotated

class CodeGenAttention(nn.Module):
    """Multi-head attention with RoPE for CodeGen"""
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.max_positions = config.n_positions
        self.attn_dropout = nn.Dropout(config.attn_pdrop)
        self.resid_dropout = nn.Dropout(config.resid_pdrop)
        self.layer_idx = layer_idx
        
        self.embed_dim = config.n_embd
        self.num_attention_heads = config.n_head
        self.head_dim = self.embed_dim // self.num_attention_heads
        self.scale_attn = math.sqrt(self.head_dim)
        
        self.qkv_proj = nn.Linear(self.embed_dim, self.embed_dim * 3, bias=False)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=False)
        
        self.rotary_dim = config.rotary_dim
        self.pos_embd_dim = self.rotary_dim or self.embed_dim
        
        self.register_buffer(
            "embed_positions", create_sinusoidal_positions(self.max_positions, self.pos_embd_dim), persistent=False
        )

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        # Compute QKV
        qkv = self.qkv_proj(hidden_states)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_attention_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, batch, heads, seq, head_dim)
        query, key, value = qkv[0], qkv[1], qkv[2]
        
        # Apply RoPE
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=hidden_states.device).unsqueeze(0)
        
        sincos = self.embed_positions[position_ids]
        sin, cos = torch.split(sincos, sincos.shape[-1] // 2, dim=-1)
        
        if self.rotary_dim is not None:
            # Only apply rotary to rotary_dim dimensions
            key = apply_rotary_pos_emb(key, sin, cos, rotary_dim=self.rotary_dim)
            query = apply_rotary_pos_emb(query, sin, cos, rotary_dim=self.rotary_dim)
        else:
            key = apply_rotary_pos_emb(key, sin, cos, rotary_dim=None)
            query = apply_rotary_pos_emb(query, sin, cos, rotary_dim=None)
        
        # Compute attention
        attn_weights = torch.matmul(query, key.transpose(-1, -2)) / self.scale_attn
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(value.dtype)
        attn_weights = self.attn_dropout(attn_weights)
        
        attn_output = torch.matmul(attn_weights, value)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        attn_output = self.resid_dropout(attn_output)
        
        return attn_output

class CodeGenMLP(nn.Module):
    """MLP for CodeGen"""
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.n_embd
        inner_dim = config.n_inner if config.n_inner is not None else 4 * self.embed_dim
        
        self.fc_in = nn.Linear(self.embed_dim, inner_dim)
        self.fc_out = nn.Linear(inner_dim, self.embed_dim)
        self.dropout = nn.Dropout(config.resid_pdrop)
        
        if config.activation_function == "gelu_new":
            self.act = gelu_new
        else:
            self.act = F.gelu

    def forward(self, hidden_states):
        hidden_states = self.fc_in(hidden_states)
        hidden_states = self.act(hidden_states)
        hidden_states = self.fc_out(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class CodeGenBlock(nn.Module):
    """Transformer block for CodeGen"""
    def __init__(self, config, layer_idx=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.attn = CodeGenAttention(config, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm(config.n_embd, eps=config.layer_norm_epsilon)
        self.mlp = CodeGenMLP(config)

    def forward(self, hidden_states, attention_mask=None, position_ids=None):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        hidden_states = self.attn(hidden_states, attention_mask=attention_mask, position_ids=position_ids)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class CodeGenModel(PreTrainedModel):
    """CodeGen base model"""
    config_class = CodeGenConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embed_dim = config.n_embd
        
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.drop = nn.Dropout(config.embd_pdrop)
        self.h = nn.ModuleList([CodeGenBlock(config, layer_idx=i) for i in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(self.embed_dim, eps=config.layer_norm_epsilon)
        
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

    def forward(self, input_ids, attention_mask=None, position_ids=None):
        batch_size, seq_len = input_ids.shape
        
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(batch_size, -1)
        
        # Create causal mask
        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), device=input_ids.device, dtype=torch.float32)
        
        # Convert attention_mask to causal mask
        causal_mask = torch.triu(torch.ones((seq_len, seq_len), device=input_ids.device), diagonal=1)
        causal_mask = causal_mask.masked_fill(causal_mask == 1, float('-inf'))
        causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
        
        hidden_states = self.wte(input_ids)
        hidden_states = self.drop(hidden_states)
        
        for block in self.h:
            hidden_states = block(hidden_states, attention_mask=causal_mask, position_ids=position_ids)
        
        hidden_states = self.ln_f(hidden_states)
        
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)

class CodeGenForCausalLM(PreTrainedModel):
    """CodeGen for causal language modeling"""
    config_class = CodeGenConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.transformer = CodeGenModel(config)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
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

    def forward(self, input_ids, attention_mask=None, labels=None, position_ids=None):
        transformer_outputs = self.transformer(input_ids, attention_mask=attention_mask, position_ids=position_ids)
        hidden_states = transformer_outputs.last_hidden_state
        
        lm_logits = self.lm_head(hidden_states)
        
        loss = None
        if labels is not None:
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        
        return CausalLMOutputWithPast(loss=loss, logits=lm_logits)

__all__ = [
    "CodeGenConfig",
    "CodeGenModel",
    "CodeGenForCausalLM",
]
