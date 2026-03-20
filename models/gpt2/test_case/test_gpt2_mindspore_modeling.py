"""GPT-2 MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_gpt2 import GPT2Config
from modeling_gpt2 import GPT2Model

@pytest.mark.mindspore
def test_mindspore_gpt2_config_default():
    """Test GPT2Config defaults in MindSpore"""
    config = GPT2Config()
    assert config.vocab_size == 50257
    assert config.n_embd == 768
    assert config.n_layer == 12

@pytest.mark.mindspore
def test_mindspore_gpt2_model_forward():
    """Test GPT2Model forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = GPT2Config(
        vocab_size=100,
        n_embd=64,
        n_layer=2,
        n_positions=32,
    )
    model = GPT2Model(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.n_embd)
