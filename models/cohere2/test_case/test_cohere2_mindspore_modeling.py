"""Cohere2 MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_cohere2 import Cohere2Config
from modeling_cohere2 import Cohere2Model, Cohere2ForCausalLM

@pytest.mark.mindspore
def test_mindspore_cohere2_config_default():
    """Test Cohere2Config defaults in MindSpore"""
    config = Cohere2Config()
    assert config.vocab_size == 256000
    assert config.hidden_size == 8192
    assert config.sliding_window == 4096

@pytest.mark.mindspore
def test_mindspore_cohere2_model_forward():
    """Test Cohere2Model forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = Cohere2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=128,
        sliding_window=16,
    )
    model = Cohere2Model(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_cohere2_causal_lm_forward():
    """Test Cohere2ForCausalLM forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = Cohere2Config(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_position_embeddings=128,
    )
    model = Cohere2ForCausalLM(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
