"""Falcon MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_falcon import FalconConfig
from modeling_falcon import FalconModel

@pytest.mark.mindspore
def test_mindspore_falcon_config_default():
    """Test FalconConfig defaults in MindSpore"""
    config = FalconConfig()
    assert config.vocab_size == 65024
    assert config.hidden_size == 4544
    assert config.num_hidden_layers == 32

@pytest.mark.mindspore
def test_mindspore_falcon_model_forward():
    """Test FalconModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = FalconConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        max_position_embeddings=32,
    )
    model = FalconModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
