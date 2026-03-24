# Copyright 2022 Bloom MindSpore model (simplified)
try:
    from utils import PreTrainedModel, CausalLMOutputWithCrossAttentions
    from configuration_bloom import BloomConfig
except ImportError:
    from .utils import PreTrainedModel, CausalLMOutputWithCrossAttentions
    from .configuration_bloom import BloomConfig

import mindspore
from mindspore import nn, mint
import math

class BloomModel(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.word_embeddings_layernorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_epsilon)
        self.ln_f = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_epsilon)

    def construct(self, input_ids):
        hidden_states = self.word_embeddings(input_ids)
        hidden_states = self.word_embeddings_layernorm(hidden_states)
        hidden_states = self.ln_f(hidden_states)
        return hidden_states

class BloomForCausalLM(PreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.transformer = BloomModel(config)
        self.lm_head = mint.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def construct(self, input_ids):
        hidden_states = self.transformer(input_ids)
        logits = self.lm_head(hidden_states)
        return CausalLMOutputWithCrossAttentions(logits=logits)

__all__ = ["BloomConfig", "BloomModel", "BloomForCausalLM"]
