"""EfficientNet MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_efficientnet import EfficientNetConfig
from modeling_efficientnet import EfficientNetModel

@pytest.mark.mindspore
def test_mindspore_efficientnet_config_default():
    """Test EfficientNetConfig defaults in MindSpore"""
    config = EfficientNetConfig()
    assert config.num_channels == 3
    assert config.hidden_dim == 1280

@pytest.mark.mindspore
def test_mindspore_efficientnet_model_forward():
    """Test EfficientNetModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = EfficientNetConfig(
        num_channels=3,
        image_size=64,
        hidden_dim=128,
    )
    model = EfficientNetModel(config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values)
    
    # After stem (stride 2): 64 -> 32
    assert outputs.last_hidden_state.shape[0] == batch_size
    assert outputs.last_hidden_state.shape[1] == config.hidden_dim
