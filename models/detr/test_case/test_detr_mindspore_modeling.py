"""DETR MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_detr import DetrConfig
from modeling_detr import DetrModel

@pytest.mark.mindspore
def test_mindspore_detr_config_default():
    """Test DetrConfig defaults in MindSpore"""
    config = DetrConfig()
    assert config.num_queries == 100
    assert config.d_model == 256

@pytest.mark.mindspore
def test_mindspore_detr_model_forward():
    """Test DETR model forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = DetrConfig(
        num_channels=3,
        num_queries=10,
        d_model=64,
    )
    model = DetrModel(config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values)
    
    assert outputs.last_hidden_state.shape == (batch_size, config.num_queries, config.d_model)
    assert outputs.encoder_hidden_states.shape[0] == batch_size
