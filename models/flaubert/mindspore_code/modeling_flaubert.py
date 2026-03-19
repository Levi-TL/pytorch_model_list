# Copyright 2019-present Flaubert model - decoupled MindSpore version (simplified)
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
from configuration_flaubert import FlaubertConfig

logger = logging.get_logger(__name__)

class FlaubertModel(PreTrainedModel):
    """Simplified Flaubert base model for MindSpore"""
    config_class = FlaubertConfig
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just embeddings
        self.word_embeddings = nn.Embedding(config.vocab_size, config.emb_dim)
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.emb_dim)
        
        if config.use_lang_emb:
            self.lang_embeddings = nn.Embedding(config.n_langs, config.emb_dim)
        else:
            self.lang_embeddings = None
        
        self.encoder_norm = nn.LayerNorm((config.emb_dim,), epsilon=config.layer_norm_eps)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, langs=None, attention_mask=None, position_ids=None):
        batch_size, seq_len = input_ids.shape
        
        # Create position_ids if not provided
        if position_ids is None:
            position_ids = mnp.arange(seq_len, dtype=mindspore.int32)
            position_ids = position_ids.broadcast_to((batch_size, seq_len))
        
        word_embeds = self.word_embeddings(input_ids)
        position_embeds = self.position_embeddings(position_ids)
        
        embeddings = word_embeds + position_embeds
        
        # Add language embeddings if enabled
        if self.lang_embeddings is not None and langs is not None:
            lang_embeds = self.lang_embeddings(langs)
            embeddings = embeddings + lang_embeds
        
        embeddings = self.encoder_norm(embeddings)
        
        return BaseModelOutput(
            last_hidden_state=embeddings,
            hidden_states=None,
        )

__all__ = [
    "FlaubertConfig",
    "FlaubertModel",
]
