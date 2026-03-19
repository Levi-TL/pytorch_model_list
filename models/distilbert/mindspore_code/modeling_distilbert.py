# Copyright 2019 DistilBERT model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    BaseModelOutput,
    logging, gelu
)
from configuration_distilbert import DistilBertConfig

logger = logging.get_logger(__name__)

class DistilBertModel(PreTrainedModel):
    """Simplified DistilBERT base model for MindSpore"""
    config_class = DistilBertConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just embeddings
        self.embeddings = nn.Embedding(config.vocab_size, config.dim)
        self.encoder_norm = nn.LayerNorm((config.dim,), epsilon=1e-12)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None, output_hidden_states=False):
        hidden_states = self.embeddings(input_ids)
        hidden_states = self.encoder_norm(hidden_states)
        
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=None,
        )

__all__ = [
    "DistilBertConfig",
    "DistilBertModel",
]
