# Copyright 2024 Cohere2 model - decoupled MindSpore version (simplified)
import math
from typing import Optional, Tuple
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPast, CausalLMOutputWithPast,
    logging, silu
)
from configuration_cohere2 import Cohere2Config

logger = logging.get_logger(__name__)

class Cohere2Model(PreTrainedModel):
    """Simplified Cohere2 base model for MindSpore"""
    config_class = Cohere2Config
    
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.norm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)

class Cohere2ForCausalLM(PreTrainedModel):
    """Simplified Cohere2 for causal language modeling"""
    config_class = Cohere2Config
    
    def __init__(self, config):
        super().__init__(config)
        self.model = Cohere2Model(config)
        self.lm_head = nn.Dense(config.hidden_size, config.vocab_size, has_bias=False)
        self.logit_scale = config.logit_scale
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, labels=None):
        outputs = self.model(input_ids)
        hidden_states = outputs.last_hidden_state
        logits = self.lm_head(hidden_states)
        
        # Apply logit scaling
        if self.logit_scale != 1.0:
            logits = logits * self.logit_scale
        
        return CausalLMOutputWithPast(logits=logits)

__all__ = ["Cohere2Config", "Cohere2Model", "Cohere2ForCausalLM"]
