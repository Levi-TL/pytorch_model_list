# Copyright 2020 T5 model - decoupled MindSpore version (simplified)
import math
import mindspore
from mindspore import nn, mint
from mindspore import mint

from utils import (
    PreTrainedModel, PreTrainedConfig,
    Seq2SeqModelOutput,
    logging
)
from configuration_t5 import T5Config

logger = logging.get_logger(__name__)

class T5Model(PreTrainedModel):
    """Simplified T5 base model for MindSpore using mint"""
    config_class = T5Config
    
    def __init__(self, config):
        super().__init__(config)
        # Simplified - just shared embeddings
        self.shared = mint.nn.Embedding(config.vocab_size, config.d_model)
        self.post_init()

    def post_init(self):
        pass

    def construct(self, input_ids, decoder_input_ids=None, attention_mask=None, decoder_attention_mask=None,
                encoder_outputs=None, output_hidden_states=False):
        # Simplified - just embeddings
        encoder_output = self.shared(input_ids)
        
        if decoder_input_ids is None:
            decoder_input_ids = input_ids
        
        decoder_output = self.shared(decoder_input_ids)
        
        return Seq2SeqModelOutput(
            last_hidden_state=decoder_output,
            encoder_last_hidden_state=encoder_output,
            encoder_hidden_states=None,
            decoder_hidden_states=None,
        )

__all__ = [
    "T5Config",
    "T5Model",
]
