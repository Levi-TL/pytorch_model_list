# Copyright 2020 DeBERTa model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutputWithPooling,
    logging, gelu
)
from configuration_deberta import DebertaConfig

logger = logging.get_logger(__name__)

class DebertaModel(PreTrainedModel):
    """Simplified DeBERTa base model for MindSpore"""
    config_class = DebertaConfig
    
    def __init__(self, config):
        super().__init__(config)
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.encoder_norm = nn.LayerNorm((config.hidden_size,), epsilon=config.layer_norm_eps)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None, token_type_ids=None):
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.encoder_norm(hidden_states)
        
        # Simple pooling (first token)
        pooled_output = hidden_states[:, 0, :]
        
        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=pooled_output,
        )

__all__ = [
    "DebertaConfig",
    "DebertaModel",
]
