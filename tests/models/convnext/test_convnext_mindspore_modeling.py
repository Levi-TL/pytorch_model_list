"""ConvNeXT MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_convnext import ConvNextConfig
from modeling_convnext import ConvNextModel

@pytest.mark.mindspore
def test_mindspore_convnext_config_default():
    """Test ConvNextConfig defaults in MindSpore"""
    config = ConvNextConfig()
    assert config.num_channels == 3
    assert config.patch_size == 4
    assert config.hidden_sizes == [96, 192, 384, 768]

@pytest.mark.mindspore
def test_mindspore_convnext_model_forward():
    """Test ConvNextModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ConvNextConfig(
        num_channels=3,
        patch_size=4,
        image_size=64,
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
    )
    model = ConvNextModel(config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values)
    
    assert outputs.last_hidden_state.shape[0] == batch_size
    assert outputs.last_hidden_state.shape[1] == config.hidden_sizes[-1]
    assert outputs.pooler_output.shape == (batch_size, config.hidden_sizes[-1])

@pytest.mark.mindspore
def test_mindspore_convnext_with_hidden_states():
    """Test ConvNextModel with hidden states output"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ConvNextConfig(
        num_channels=3,
        patch_size=4,
        image_size=64,
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
    )
    model = ConvNextModel(config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == config.num_stages
