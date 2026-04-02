"""GIT MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_git import GitVisionConfig, GitConfig
from modeling_git import GitVisionModel, GitModel

@pytest.mark.mindspore
def test_mindspore_git_vision_config_default():
    """Test GitVisionConfig defaults in MindSpore"""
    config = GitVisionConfig()
    assert config.hidden_size == 768
    assert config.image_size == 224

@pytest.mark.mindspore
def test_mindspore_git_config_default():
    """Test GitConfig defaults in MindSpore"""
    config = GitConfig()
    assert config.vocab_size == 50000
    assert config.hidden_size == 768

@pytest.mark.mindspore
def test_mindspore_git_vision_model_forward():
    """Test GitVisionModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = GitVisionConfig(
        hidden_size=64,
        image_size=64,
        patch_size=8,
    )
    model = GitVisionModel(config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values)
    
    expected_patches = (64 // 8) ** 2
    assert outputs.last_hidden_state.shape == (batch_size, expected_patches, 64)

@pytest.mark.mindspore
def test_mindspore_git_model_forward():
    """Test GitModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = GitConfig(
        vocab_size=100,
        hidden_size=64,
    )
    model = GitModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, 64)
