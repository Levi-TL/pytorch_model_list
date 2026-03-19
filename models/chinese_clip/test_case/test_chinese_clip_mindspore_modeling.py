"""Chinese-CLIP MindSpore modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add mindspore_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_chinese_clip import ChineseCLIPConfig, ChineseCLIPTextConfig, ChineseCLIPVisionConfig
from modeling_chinese_clip import ChineseCLIPModel, ChineseCLIPTextModel, ChineseCLIPVisionModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.mindspore
def test_mindspore_chinese_clip_text_config_default():
    """Test ChineseCLIPTextConfig defaults in MindSpore"""
    config = ChineseCLIPTextConfig()
    assert config.vocab_size == 30522
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.type_vocab_size == 2

@pytest.mark.mindspore
def test_mindspore_chinese_clip_vision_config_default():
    """Test ChineseCLIPVisionConfig defaults in MindSpore"""
    config = ChineseCLIPVisionConfig()
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.image_size == 224

@pytest.mark.mindspore
def test_mindspore_chinese_clip_config_default():
    """Test ChineseCLIPConfig defaults in MindSpore"""
    config = ChineseCLIPConfig()
    assert config.projection_dim == 512
    assert config.text_config is not None
    assert config.vision_config is not None

# ========== Modeling Tests ==========

@pytest.fixture
def small_text_config():
    """Small text config for testing"""
    return ChineseCLIPTextConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )

@pytest.fixture
def small_vision_config():
    """Small vision config for testing"""
    return ChineseCLIPVisionConfig(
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
def test_mindspore_chinese_clip_text_model_forward(small_text_config):
    """Test ChineseCLIPTextModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    model = ChineseCLIPTextModel(small_text_config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, small_text_config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_text_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_text_config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_chinese_clip_vision_model_forward(small_vision_config):
    """Test ChineseCLIPVisionModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    model = ChineseCLIPVisionModel(small_vision_config)
    
    batch_size = 2
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(pixel_values)
    
    # Expected patches: (64/16)^2 + 1 class token = 16 + 1 = 17
    expected_patches = (64 // 16) ** 2 + 1
    assert outputs.last_hidden_state.shape == (batch_size, expected_patches, small_vision_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_vision_config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_chinese_clip_model_forward(small_text_config, small_vision_config):
    """Test ChineseCLIPModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ChineseCLIPConfig(
        text_config=small_text_config,
        vision_config=small_vision_config,
        projection_dim=32,
    )
    model = ChineseCLIPModel(config)
    
    batch_size = 2
    input_ids = mnp.randint(0, small_text_config.vocab_size, (batch_size, 10), dtype=mindspore.int32)
    pixel_values = mnp.randn(batch_size, 3, 64, 64).astype(mindspore.float32)
    
    outputs = model(input_ids=input_ids, pixel_values=pixel_values)
    
    assert outputs.text_embeds is not None
    assert outputs.image_embeds is not None
    assert outputs.logits_per_image.shape == (batch_size, batch_size)
    assert outputs.logits_per_text.shape == (batch_size, batch_size)
