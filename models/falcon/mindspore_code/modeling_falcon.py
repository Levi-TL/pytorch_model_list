# Copyright 2023 Falcon model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPast,
    logging, gelu
)
from configuration_falcon import FalconConfig

logger = logging.get_logger(__name__)

class FalconModel(PreTrainedModel):
    """Simplified Falcon base model for MindSpore"""
    config_class = FalconConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just embeddings and final layernorm
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.final_layernorm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_epsilon)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None, position_ids=None, past_key_values=None, use_cache=False, output_hidden_states=False):
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = self.final_layernorm(hidden_states)
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
            hidden_states=None,
        )

__all__ = [
    "FalconConfig",
    "FalconModel",
]
