"""CLIPSeg modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_clipseg import CLIPSegConfig, CLIPSegTextConfig, CLIPSegVisionConfig
from modeling_clipseg import CLIPSegModel, CLIPSegTextModel, CLIPSegVisionModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_clipseg_text_config_default():
    """Test CLIPSegTextConfig defaults"""
    config = CLIPSegTextConfig()
    assert config.vocab_size == 49408
    assert config.hidden_size == 512
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 8

@pytest.mark.pytorch
def test_clipseg_vision_config_default():
    """Test CLIPSegVisionConfig defaults"""
    config = CLIPSegVisionConfig()
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.image_size == 224

@pytest.mark.pytorch
def test_clipseg_config_default():
    """Test CLIPSegConfig defaults"""
    config = CLIPSegConfig()
    assert config.projection_dim == 512
    assert config.extract_layers == [3, 6, 9]
    assert config.reduce_dim == 64
    assert config.text_config is not None
    assert config.vision_config is not None

# ========== Modeling Tests ==========

@pytest.fixture
def small_text_config():
    """Small text config for testing"""
    return CLIPSegTextConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
    )

@pytest.fixture
def small_vision_config():
    """Small vision config for testing"""
    return CLIPSegVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=64,
        patch_size=16,
        num_channels=3,
        attention_dropout=0.0,
    )

@pytest.mark.pytorch
def test_clipseg_text_model_forward(small_text_config):
    """Test CLIPSegTextModel forward pass"""
    model = CLIPSegTextModel(small_text_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_text_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_text_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_text_config.hidden_size)

@pytest.mark.pytorch
def test_clipseg_vision_model_forward(small_vision_config):
    """Test CLIPSegVisionModel forward pass"""
    model = CLIPSegVisionModel(small_vision_config)
    model.eval()
    
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values)
    
    expected_patches = (64 // 16) ** 2 + 1
    assert outputs.last_hidden_state.shape == (batch_size, expected_patches, small_vision_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_vision_config.hidden_size)

@pytest.mark.pytorch
def test_clipseg_model_segmentation(small_text_config, small_vision_config):
    """Test CLIPSegModel segmentation forward pass"""
    config = CLIPSegConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
        projection_dim=32,
        reduce_dim=16,
    )
    model = CLIPSegModel(config)
    model.eval()
    
    batch_size = 2
    input_ids = torch.randint(0, small_text_config.vocab_size, (batch_size, 10))
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, pixel_values=pixel_values, return_segmentation=True)
    
    assert outputs.logits is not None
    assert outputs.logits.shape == (batch_size, 64, 64)  # Segmentation mask
    assert outputs.conditional_embeddings is not None
    assert outputs.conditional_embeddings.shape == (batch_size, 32)

@pytest.mark.pytorch
def test_clipseg_text_only(small_text_config, small_vision_config):
    """Test CLIPSegModel with text only"""
    config = CLIPSegConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
    )
    model = CLIPSegModel(config)
    model.eval()
    
    input_ids = torch.randint(0, small_text_config.vocab_size, (2, 10))
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, return_segmentation=False)
    
    assert outputs.conditional_embeddings is not None
    assert outputs.logits is None

@pytest.mark.pytorch
def test_clipseg_vision_only(small_text_config, small_vision_config):
    """Test CLIPSegModel with vision only"""
    config = CLIPSegConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
    )
    model = CLIPSegModel(config)
    model.eval()
    
    pixel_values = torch.randn(2, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values=pixel_values, return_segmentation=False)
    
    assert outputs.logits is None
    assert outputs.conditional_embeddings is None
