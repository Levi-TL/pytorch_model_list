# Copyright 2021 Blenderbot MindSpore model (simplified)
try:
    from utils import PreTrainedModel, Seq2SeqLMOutput
    from configuration_blenderbot import BlenderbotConfig
except ImportError:
    from .utils import PreTrainedModel, Seq2SeqLMOutput
    from .configuration_blenderbot import BlenderbotConfig

import mindspore
from mindspore import nn, mint
import math

class BlenderbotAttention(nn.Cell):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = mint.nn.Linear(embed_dim, embed_dim)
        self.k_proj = mint.nn.Linear(embed_dim, embed_dim)
        self.v_proj = mint.nn.Linear(embed_dim, embed_dim)
        self.out_proj = mint.nn.Linear(embed_dim, embed_dim)

    def construct(self, query, key, value, attention_mask=None):
        bsz, tgt_len, _ = query.shape
        
        q = self.q_proj(query).view(bsz, tgt_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(bsz, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        attn_weights = mint.matmul(q, k.transpose(2, 3)) / math.sqrt(self.head_dim)
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = mint.nn.functional.softmax(attn_weights, dim=-1)
        attn_output = mint.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).reshape(bsz, tgt_len, self.embed_dim)
        return self.out_proj(attn_output)

class BlenderbotEncoderLayer(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.self_attn = BlenderbotAttention(config.d_model, config.encoder_attention_heads, config.dropout)
        self.self_attn_layer_norm = nn.LayerNorm((config.d_model,))
        self.fc1 = mint.nn.Linear(config.d_model, config.encoder_ffn_dim)
        self.fc2 = mint.nn.Linear(config.encoder_ffn_dim, config.d_model)
        self.final_layer_norm = nn.LayerNorm((config.d_model,))

    def construct(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, hidden_states, hidden_states, attention_mask)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = mint.nn.functional.gelu(self.fc1(hidden_states))
        hidden_states = self.fc2(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states

class BlenderbotEncoder(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.embed_scale = math.sqrt(config.d_model) if config.scale_embedding else 1.0
        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.embed_positions = nn.Embedding(config.max_position_embeddings, config.d_model)
        self.layers = nn.CellList([BlenderbotEncoderLayer(config) for _ in range(config.encoder_layers)])
        self.layer_norm = nn.LayerNorm((config.d_model,))

    def construct(self, input_ids, attention_mask=None):
        inputs_embeds = self.embed_tokens(input_ids) * self.embed_scale
        positions = mint.arange(input_ids.shape[1]).expand_dims(0)
        embed_pos = self.embed_positions(positions)
        hidden_states = inputs_embeds + embed_pos
        
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_mask)
        
        return self.layer_norm(hidden_states)

class BlenderbotModel(PreTrainedModel):
    config_class = BlenderbotConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.encoder = BlenderbotEncoder(config)
        self.lm_head = mint.nn.Linear(config.d_model, config.vocab_size, bias=False)

    def construct(self, input_ids, attention_mask=None):
        encoder_outputs = self.encoder(input_ids, attention_mask)
        logits = self.lm_head(encoder_outputs)
        return Seq2SeqLMOutput(logits=logits)

class BlenderbotForConditionalGeneration(BlenderbotModel):
    pass

__all__ = ["BlenderbotConfig", "BlenderbotModel", "BlenderbotForConditionalGeneration"]
