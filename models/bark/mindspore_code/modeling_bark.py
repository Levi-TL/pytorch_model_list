# Copyright 2023 Bark model - MindSpore version (simplified)
import math
import mindspore
from mindspore import nn, mint, ops
from mindspore import mint

try:
    from utils import PreTrainedModel, CausalLMOutputWithPast
    from configuration_bark import BarkSemanticConfig
except ImportError:
    from .utils import PreTrainedModel, CausalLMOutputWithPast
    from .configuration_bark import BarkSemanticConfig

class BarkSelfAttention(nn.Cell):
    def __init__(self, config, is_causal=False, layer_idx=None):
        super().__init__()
        self.dropout = config.dropout
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.att_proj = mint.nn.Linear(config.hidden_size, 3 * config.hidden_size, bias=config.bias)
        self.out_proj = mint.nn.Linear(config.hidden_size, config.hidden_size, bias=config.bias)
        self.is_causal = is_causal
        if is_causal:
            bias = mint.tril(mint.ones((config.block_size, config.block_size))).expand_dims(0).expand_dims(0)
            self.bias = mindspore.Tensor(bias, dtype=mindspore.bool_)

    def construct(self, hidden_states, attention_mask=None):
        qkv = self.att_proj(hidden_states)
        q, k, v = mint.chunk(qkv, 3, dim=-1)
        attn_weights = mint.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(self.head_dim))
        if self.is_causal:
            seq_len = q.shape[1]
            attn_weights = attn_weights.masked_fill(~self.bias[:, :, :seq_len, :seq_len], float("-inf"))
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = mint.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = mint.matmul(attn_weights, v)
        return self.out_proj(attn_output)

class BarkMLP(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.in_proj = mint.nn.Linear(config.hidden_size, 4 * config.hidden_size, bias=config.bias)
        self.out_proj = mint.nn.Linear(4 * config.hidden_size, config.hidden_size, bias=config.bias)

    def construct(self, hidden_states):
        hidden_states = self.in_proj(hidden_states)
        hidden_states = mint.nn.functional.gelu(hidden_states)
        return self.out_proj(hidden_states)

class BarkBlock(nn.Cell):
    def __init__(self, config, is_causal=False, layer_idx=None):
        super().__init__()
        self.ln_1 = nn.LayerNorm((config.hidden_size,), epsilon=1e-5)
        self.attn = BarkSelfAttention(config, is_causal=is_causal, layer_idx=layer_idx)
        self.ln_2 = nn.LayerNorm((config.hidden_size,), epsilon=1e-5)
        self.mlp = BarkMLP(config)

    def construct(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.ln_1(hidden_states)
        hidden_states = self.attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.ln_2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

class BarkModel(PreTrainedModel):
    config_class = BarkSemanticConfig
    def __init__(self, config):
        super().__init__(config)
        self.wte = nn.Embedding(config.input_vocab_size, config.hidden_size)
        self.wpe = nn.Embedding(config.block_size, config.hidden_size)
        self.h = nn.CellList([BarkBlock(config, is_causal=True, layer_idx=i) for i in range(config.num_layers)])
        self.ln_f = nn.LayerNorm((config.hidden_size,), epsilon=1e-5)
        self.lm_head = mint.nn.Linear(config.hidden_size, config.output_vocab_size, bias=False)

    def construct(self, input_ids, attention_mask=None):
        position_ids = mint.arange(input_ids.shape[1]).expand_dims(0)
        hidden_states = self.wte(input_ids) + self.wpe(position_ids)
        for block in self.h:
            hidden_states = block(hidden_states, attention_mask)
        hidden_states = self.ln_f(hidden_states)
        return CausalLMOutputWithPast(logits=self.lm_head(hidden_states))

__all__ = ["BarkModel", "BarkSelfAttention", "BarkMLP", "BarkBlock"]
