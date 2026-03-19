# Copyright 2018 ELECTRA model - decoupled MindSpore version (simplified)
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
from configuration_electra import ElectraConfig

logger = logging.get_logger(__name__)

class ElectraModel(PreTrainedModel):
    """Simplified ELECTRA base model for MindSpore"""
    config_class = ElectraConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just embeddings
        self.word_embeddings = nn.Embedding(config.vocab_size, config.embedding_size)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.embedding_size)
        self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.embedding_size)
        
        self.encoder_norm = nn.LayerNorm((config.embedding_size,), epsilon=config.layer_norm_eps)
        
        # Projection if needed
        if config.embedding_size != config.hidden_size:
            self.embedding_projection = nn.Dense(config.embedding_size, config.hidden_size)
        else:
            self.embedding_projection = None
        
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None):
        batch_size, seq_len = input_ids.shape
        
        # Create position_ids if not provided
        if position_ids is None:
            position_ids = mnp.arange(seq_len, dtype=mindspore.int32)
            position_ids = position_ids.broadcast_to((batch_size, seq_len))
        
        # Create token_type_ids if not provided
        if token_type_ids is None:
            token_type_ids = mnp.zeros((batch_size, seq_len), dtype=mindspore.int32)
        
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        token_type_embeds = self.token_type_embeddings(token_type_ids)
        
        embeddings = word_embeds + position_embeds + token_type_embeds
        embeddings = self.encoder_norm(embeddings)
        
        if self.embedding_projection is not None:
            embeddings = self.embedding_projection(embeddings)
        
        # Pooler (first token)
        pooled_output = embeddings[:, 0, :]
        
        return BaseModelOutputWithPooling(
            last_hidden_state=embeddings,
            pooler_output=pooled_output,
        )

__all__ = [
    "ElectraConfig",
    "ElectraModel",
]
