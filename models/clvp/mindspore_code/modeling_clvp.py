# Copyright 2023 CLVP model - decoupled MindSpore version (simplified)
import math
from typing import Optional, Tuple
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling, ClvpOutput,
    logging, gelu, rotate_half, apply_rotary_pos_emb
)
from configuration_clvp import ClvpConfig, ClvpEncoderConfig

logger = logging.get_logger(__name__)

class ClvpEncoder(PreTrainedModel):
    """Simplified CLVP encoder for MindSpore"""
    config_class = ClvpEncoderConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layer_norm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.projection = nn.Dense(config.hidden_size, config.projection_dim, has_bias=False)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids):
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.layer_norm(hidden_states)
        
        # Pool based on summary_type
        if self.config.summary_type == "mean":
            pooled = hidden_states.mean(axis=1)
        elif self.config.summary_type == "last":
            pooled = hidden_states[:, -1, :]
        elif self.config.summary_type == "first":
            pooled = hidden_states[:, 0, :]
        else:
            pooled = hidden_states.mean(axis=1)
        
        pooled = self.projection(pooled)
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=pooled
        )

class ClvpPreTrainedModel(PreTrainedModel):
    """Base class for CLVP models"""
    config_class = ClvpConfig

class ClvpModel(ClvpPreTrainedModel):
    """Complete CLVP model for text-to-speech synthesis"""
    def __init__(self, config: ClvpConfig):
        super().__init__(config)
        
        if not isinstance(config.text_config, ClvpEncoderConfig):
            config.text_config = ClvpEncoderConfig(**config.text_config)
        if not isinstance(config.speech_config, ClvpEncoderConfig):
            config.speech_config = ClvpEncoderConfig(**config.speech_config)
        
        self.text_encoder = ClvpEncoder(config.text_config)
        self.speech_encoder = ClvpEncoder(config.speech_config)
        
        self.logit_scale = Parameter(mnp.full((), config.logit_scale_init_value, dtype=mindspore.float32))
        
        self.post_init()
        self.l2_normalize = ops.L2Normalize(axis=-1, epsilon=1e-12)
        self.matmul = ops.MatMul(transpose_b=True)

    def post_init(self):
        pass

    def construct(self, input_ids=None, speech_ids=None):
        text_embeds = None
        speech_embeds = None
        
        if input_ids is not None:
            text_outputs = self.text_encoder(input_ids)
            text_embeds = self.l2_normalize(text_outputs.pooler_output)
        
        if speech_ids is not None:
            speech_outputs = self.speech_encoder(speech_ids)
            speech_embeds = self.l2_normalize(speech_outputs.pooler_output)
        
        logits_per_text = None
        logits_per_speech = None
        
        if text_embeds is not None and speech_embeds is not None:
            logit_scale = ops.exp(self.logit_scale)
            logits_per_speech = logit_scale * self.matmul(speech_embeds, text_embeds)
            logits_per_text = logits_per_speech.transpose()
        
        return ClvpOutput(
            logits_per_text=logits_per_text,
            logits_per_speech=logits_per_speech,
            text_embeds=text_embeds,
            speech_embeds=speech_embeds
        )

__all__ = [
    "ClvpConfig",
    "ClvpEncoderConfig",
    "ClvpPreTrainedModel",
    "ClvpModel",
    "ClvpEncoder",
]
