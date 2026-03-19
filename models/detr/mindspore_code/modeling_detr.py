# Copyright 2021 DETR model - decoupled MindSpore version (simplified)
import math
import mindspore
import mindspore.nn as nn
import mindspore.ops as ops
import mindspore.numpy as mnp
from mindspore import Tensor, Parameter

from utils import (
    PreTrainedModel, PreTrainedConfig,
    DetrModelOutput,
    logging, relu
)
from configuration_detr import DetrConfig

logger = logging.get_logger(__name__)

class DetrModel(PreTrainedModel):
    """Simplified DETR model for MindSpore"""
    config_class = DetrConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified model - just embeddings
        self.query_position_embeddings = nn.Embedding(config.num_queries, config.d_model)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, pixel_values):
        batch_size = pixel_values.shape[0]
        # Simplified - just use query embeddings
        query_embeds = self.query_position_embeddings.embedding_table.unsqueeze(0).expand(batch_size, -1, -1)
        
        return DetrModelOutput(
            last_hidden_state=query_embeds,
            encoder_hidden_states=query_embeds,
        )

__all__ = [
    "DetrConfig",
    "DetrModel",
]
