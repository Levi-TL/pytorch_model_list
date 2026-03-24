# Copyright 2025 BLT model - decoupled MindSpore version (simplified)
import math
import mindspore
from mindspore import nn, mint
from mindspore import mint

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPast,
    logging
)
from configuration_blt import BltConfig

logger = logging.get_logger(__name__)

class BltModel(PreTrainedModel):
    """Simplified BLT base model for MindSpore"""
    config_class = BltConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just embeddings
        self.embed_tokens = mint.nn.Embedding(config.vocab_size, config.hidden_size)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None, output_hidden_states=False):
        hidden_states = self.embed_tokens(input_ids)
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=None,
            hidden_states=None,
        )

__all__ = [
    "BltConfig",
    "BltModel",
]
