# Copyright 2023 CLAP model - decoupled MindSpore version (simplified)
import math
from typing import Optional, Tuple, Union
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter, mint

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, ClapOutput,
    logging, gelu, relu
)
from configuration_clap import ClapConfig, ClapTextConfig, ClapAudioConfig

logger = logging.get_logger(__name__)

class ClapAttention(nn.Cell):
    """Multi-head attention for CLAP"""
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        self.k_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        self.v_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        self.out_proj = nn.Dense(self.embed_dim, self.embed_dim, has_bias=True)
        
        self.dropout = getattr(config, 'attention_probs_dropout_prob', 
                              getattr(config, 'attention_dropout', 0.0))
        self.softmax = nn.Softmax(axis=-1)
        self.dropout_layer = mint.nn.Dropout(p=self.dropout)

    def construct(self, hidden_states, attention_mask=None):
        batch_size, seq_len, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(hidden_states).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        
        attn_weights = ops.matmul(q, k.transpose(0, 1, 3, 2)) * self.scale
        
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        attn_weights = self.softmax(attn_weights)
        attn_weights = self.dropout_layer(attn_weights)
        
        attn_output = ops.matmul(attn_weights, v)
        attn_output = attn_output.transpose(0, 2, 1, 3).view(batch_size, seq_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)
        
        return attn_output

class ClapMLP(nn.Cell):
    """MLP for CLAP"""
    def __init__(self, config):
        super().__init__()
        self.fc1 = nn.Dense(config.hidden_size, config.intermediate_size, has_bias=True)
        self.fc2 = nn.Dense(config.intermediate_size, config.hidden_size, has_bias=True)
        
        if config.hidden_act == "gelu":
            self.activation = gelu
        elif config.hidden_act == "relu":
            self.activation = relu
        else:
            self.activation = gelu
        
        self.dropout = mint.nn.Dropout(p=getattr(config, 'hidden_dropout_prob', 0.0))

    def construct(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.fc2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states

class ClapEncoderLayer(nn.Cell):
    """Transformer encoder layer for CLAP"""
    def __init__(self, config):
        super().__init__()
        self.self_attn = ClapAttention(config)
        self.layer_norm1 = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.mlp = ClapMLP(config)
        self.layer_norm2 = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, hidden_states, attention_mask=None):
        residual = hidden_states
        hidden_states = self.layer_norm1(hidden_states)
        hidden_states = self.self_attn(hidden_states, attention_mask)
        hidden_states = residual + hidden_states
        
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states

class ClapTextEmbeddings(nn.Cell):
    """Text embeddings for CLAP (BERT-style)"""
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size)
        
        self.LayerNorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(p=config.hidden_dropout_prob)
        self.expand_dims = ops.ExpandDims()

    def construct(self, input_ids, token_type_ids=None):
        seq_length = input_ids.shape[1]
        position_ids = ops.arange(seq_length).expand_dims(0)
        
        if token_type_ids is None:
            token_type_ids = ops.zeros_like(input_ids)
        
        word_embeddings = self.word_embeddings(input_ids)
        position_embeddings = self.position_embeddings(position_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeddings + position_embeddings + token_type_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings

class ClapTextEncoder(nn.Cell):
    """Text encoder for CLAP (BERT-style)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = ClapTextEmbeddings(config)
        self.encoder = nn.CellList([ClapEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def construct(self, input_ids, token_type_ids=None, attention_mask=None):
        hidden_states = self.embeddings(input_ids, token_type_ids)
        
        if attention_mask is not None:
            attention_mask = ops.expand_dims(attention_mask, 1)
            attention_mask = ops.expand_dims(attention_mask, 1)
            attention_mask = (1.0 - attention_mask) * -10000.0
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states, attention_mask)
        
        return hidden_states

class ClapTextModel(PreTrainedModel):
    """CLAP text model"""
    config_class = ClapTextConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.text_model = ClapTextEncoder(config)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, token_type_ids=None, attention_mask=None):
        text_outputs = self.text_model(input_ids, token_type_ids, attention_mask)
        # Take the [CLS] token representation (first token)
        pooled_output = text_outputs[:, 0, :]
        return BaseModelOutputWithPooling(last_hidden_state=text_outputs, pooler_output=pooled_output)

class ClapAudioEmbeddings(nn.Cell):
    """Audio embeddings for CLAP (spectrogram as image)"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_mel_bins = config.num_mel_bins
        self.patch_size = config.patch_size
        
        self.class_embedding = Parameter(ops.randn(self.embed_dim))
        self.patch_embedding = nn.Conv2d(
            1,  # Single channel spectrogram
            self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            pad_mode='valid',
            has_bias=False
        )
        self.position_embedding = nn.Embedding(1000, self.embed_dim)
        self.expand_dims = ops.ExpandDims()

    def construct(self, input_features):
        batch_size = input_features.shape[0]
        
        patch_embeds = self.patch_embedding(input_features)
        patch_embeds = patch_embeds.view(batch_size, self.embed_dim, -1)
        patch_embeds = patch_embeds.transpose(0, 2, 1)
        
        class_embeds = self.class_embedding.expand_dims(0).expand_dims(0)
        class_embeds = class_embeds.broadcast_to((batch_size, 1, self.embed_dim))
        embeddings = ops.concat([class_embeds, patch_embeds], axis=1)
        
        position_ids = ops.arange(embeddings.shape[1]).expand_dims(0)
        position_embeddings = self.position_embedding(position_ids)
        embeddings = embeddings + position_embeddings
        return embeddings

class ClapAudioEncoder(nn.Cell):
    """Audio encoder for CLAP (ViT-style)"""
    def __init__(self, config):
        super().__init__()
        self.embeddings = ClapAudioEmbeddings(config)
        self.encoder = nn.CellList([ClapEncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.post_layernorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)

    def construct(self, input_features):
        hidden_states = self.embeddings(input_features)
        
        for layer in self.encoder:
            hidden_states = layer(hidden_states)
        
        hidden_states = self.post_layernorm(hidden_states)
        return hidden_states

class ClapAudioModel(PreTrainedModel):
    """CLAP audio model"""
    config_class = ClapAudioConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.audio_model = ClapAudioEncoder(config)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_features):
        audio_outputs = self.audio_model(input_features)
        # Take the [CLS] token representation (first token)
        pooled_output = audio_outputs[:, 0, :]
        return BaseModelOutputWithPooling(last_hidden_state=audio_outputs, pooler_output=pooled_output)

class ClapPreTrainedModel(PreTrainedModel):
    """Base class for CLAP models"""
    config_class = ClapConfig

class ClapModel(ClapPreTrainedModel):
    """Complete CLAP model (audio-text contrastive)"""
    def __init__(self, config: ClapConfig):
        super().__init__(config)
        
        if not isinstance(config.text_config, ClapTextConfig):
            config.text_config = ClapTextConfig(**config.text_config)
        if not isinstance(config.audio_config, ClapAudioConfig):
            config.audio_config = ClapAudioConfig(**config.audio_config)
        
        self.text_model = ClapTextModel(config.text_config)
        self.audio_model = ClapAudioModel(config.audio_config)
        
        self.text_projection = nn.Dense(config.text_config.hidden_size, config.projection_dim, has_bias=False)
        self.audio_projection = nn.Dense(config.audio_config.hidden_size, config.projection_dim, has_bias=False)
        
        self.logit_scale = Parameter(mnp.full((), config.logit_scale_init_value, dtype=mindspore.float32))
        
        self.post_init()
        self.l2_normalize = ops.L2Normalize(axis=-1, epsilon=1e-12)
        self.matmul = ops.MatMul(transpose_b=True)

    def post_init(self):
        pass

    def construct(self, input_ids=None, input_features=None, token_type_ids=None, attention_mask=None):
        text_embeds = None
        audio_embeds = None
        
        if input_ids is not None:
            text_outputs = self.text_model(input_ids, token_type_ids, attention_mask)
            text_embeds = self.text_projection(text_outputs.pooler_output)
            text_embeds = self.l2_normalize(text_embeds)
        
        if input_features is not None:
            audio_outputs = self.audio_model(input_features)
            audio_embeds = self.audio_projection(audio_outputs.pooler_output)
            audio_embeds = self.l2_normalize(audio_embeds)
        
        logits_per_audio = None
        logits_per_text = None
        
        if text_embeds is not None and audio_embeds is not None:
            logit_scale = ops.exp(self.logit_scale)
            logits_per_audio = logit_scale * self.matmul(audio_embeds, text_embeds)
            logits_per_text = logits_per_audio.transpose()
        
        return ClapOutput(
            logits_per_audio=logits_per_audio,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            audio_embeds=audio_embeds
        )

__all__ = [
    "ClapConfig",
    "ClapTextConfig", 
    "ClapAudioConfig",
    "ClapPreTrainedModel",
    "ClapModel",
    "ClapTextModel",
    "ClapAudioModel",
]
