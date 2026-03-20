# Copyright 2018 GPT-2 model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPastAndCrossAttentions,
    logging
)
from configuration_gpt2 import GPT2Config

logger = logging.get_logger(__name__)

class GPT2Model(PreTrainedModel):
    """Simplified GPT-2 base model for MindSpore"""
    config_class = GPT2Config
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just embeddings and final layernorm
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.n_positions, config.n_embd)
        self.ln_f = nn.LayerNorm((config.n_embd,), epsilon=config.layer_norm_epsilon)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, output_hidden_states=False):
        batch_size, seq_length = input_ids.shape
        
        # Create position_ids if not provided
        if position_ids is None:
            position_ids = mnp.arange(seq_length, dtype=mindspore.int32)
            position_ids = position_ids.broadcast_to((batch_size, seq_length))
        
        inputs_embeds = self.wte(input_ids)
        position_embeds = self.wpe(position_ids)
        hidden_states = inputs_embeds + position_embeds
        hidden_states = self.ln_f(hidden_states)
        
        return BaseModelOutputWithPastAndCrossAttentions(
            last_hidden_state=hidden_states,
            past_key_values=None,
            hidden_states=None,
        )

__all__ = [
    "GPT2Config",
    "GPT2Model",
]
