"""CLIP MindSpore modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add mindspore_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig
from modeling_clip import CLIPModel, CLIPTextModel, CLIPVisionModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.mindspore
def test_mindspore_clip_text_config_default():
    """Test CLIPTextConfig defaults in MindSpore"""
    config = CLIPTextConfig()
    assert config.vocab_size == 49408
    assert config.hidden_size == 512
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 8

@pytest.mark.mindspore
def test_mindspore_clip_vision_config_default():
    """Test CLIPVisionConfig defaults in MindSpore"""
    config = CLIPVisionConfig()
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12

@pytest.mark.mindspore
def test_mindspore_clip_config_default():
    """Test CLIPConfig defaults in MindSpore"""
    config = CLIPConfig()
    assert config.projection_dim == 512
    assert config.text_config is not None
    assert config.vision_config is not None

# ========== Modeling Tests ==========

@pytest.fixture
def small_text_config():
    """Small text config for testing"""
    return CLIPTextConfig(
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
    return CLIPVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=64,
        patch_size=16,
        num_channels=3,
        attention_dropout=0.0,
    )

@pytest.mark.mindspore
def test_mindspore_clip_text_model_forward(small_text_config):
    """Test CLIPTextModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    model = CLIPTextModel(small_text_config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, small_text_config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_text_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_text_config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_clip_vision_model_forward(small_vision_config):
    """Test CLIPVisionModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    model = CLIPVisionModel(small_vision_config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values)
    
    # Expected patches: (64/16)^2 + 1 class token = 16 + 1 = 17
    expected_patches = (64 // 16) ** 2 + 1
    assert outputs.last_hidden_state.shape == (batch_size, expected_patches, small_vision_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_vision_config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_clip_model_forward(small_text_config, small_vision_config):
    """Test CLIPModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = CLIPConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
        projection_dim=32,
    )
    model = CLIPModel(config)
    
    batch_size = 2
    input_ids = mnp.randint(0, small_text_config.vocab_size, (batch_size, 10), dtype=mindspore.int32)
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(input_ids=input_ids, pixel_values=pixel_values)
    
    assert outputs.text_embeds is not None
    assert outputs.image_embeds is not None
    assert outputs.logits_per_image.shape == (batch_size, batch_size)
    assert outputs.logits_per_text.shape == (batch_size, batch_size)

@pytest.mark.mindspore
def test_mindspore_clip_text_only(small_text_config, small_vision_config):
    """Test CLIPModel with text only in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = CLIPConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
    )
    model = CLIPModel(config)
    
    input_ids = mnp.randint(0, small_text_config.vocab_size, (2, 10), dtype=mindspore.int32)
    
    outputs = model(input_ids=input_ids)
    
    assert outputs.text_embeds is not None
    assert outputs.image_embeds is None
    assert outputs.logits_per_image is None

@pytest.mark.mindspore
def test_mindspore_clip_vision_only(small_text_config, small_vision_config):
    """Test CLIPModel with vision only in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = CLIPConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
    )
    model = CLIPModel(config)
    
    pixel_values = mnp.randn(2, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values=pixel_values)
    
    assert outputs.text_embeds is None
    assert outputs.image_embeds is not None
    assert outputs.logits_per_image is None
