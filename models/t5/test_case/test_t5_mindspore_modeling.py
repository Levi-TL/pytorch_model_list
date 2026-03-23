"""T5 MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_t5 import T5Config
from modeling_t5 import T5Model

@pytest.mark.mindspore
def test_mindspore_t5_config_default():
    """Test T5Config defaults in MindSpore"""
    config = T5Config()
    assert config.vocab_size == 32128
    assert config.d_model == 512
    assert config.num_layers == 6

@pytest.mark.mindspore
def test_mindspore_t5_model_forward():
    """Test T5Model forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = T5Config(
        vocab_size=100,
        d_model=64,
        num_layers=2,
    )
    model = T5Model(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    decoder_input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids, decoder_input_ids=decoder_input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.d_model)
    assert outputs.encoder_last_hidden_state.shape == (batch_size, seq_len, config.d_model)
