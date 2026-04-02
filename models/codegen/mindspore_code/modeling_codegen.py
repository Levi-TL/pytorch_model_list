# Copyright 2022 CodeGen model - decoupled MindSpore version (simplified)
import math
from typing import Optional, Tuple
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter, mint

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPast, CausalLMOutputWithPast,
    logging, gelu_new
)
from configuration_codegen import CodeGenConfig

logger = logging.get_logger(__name__)

class CodeGenModel(PreTrainedModel):
    """Simplified CodeGen base model for MindSpore"""
    config_class = CodeGenConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embed_dim = config.n_embd
        self.wte = nn.Embedding(config.vocab_size, self.embed_dim)
        self.drop = mint.nn.Dropout(p=config.embd_pdrop)
        self.ln_f = nn.LayerNorm((self.embed_dim,), epsilon=config.layer_norm_epsilon)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids):
        hidden_states = self.wte(input_ids)
        hidden_states = self.drop(hidden_states)
        hidden_states = self.ln_f(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states)

class CodeGenForCausalLM(PreTrainedModel):
    """Simplified CodeGen for causal language modeling"""
    config_class = CodeGenConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.transformer = CodeGenModel(config)
        self.lm_head = nn.Dense(config.n_embd, config.vocab_size, has_bias=False)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, labels=None):
        transformer_outputs = self.transformer(input_ids)
        hidden_states = transformer_outputs.last_hidden_state
        lm_logits = self.lm_head(hidden_states)
        return CausalLMOutputWithPast(logits=lm_logits)

__all__ = ["CodeGenConfig", "CodeGenModel", "CodeGenForCausalLM"]
