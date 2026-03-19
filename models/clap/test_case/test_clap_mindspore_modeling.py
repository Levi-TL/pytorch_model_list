"""CLAP MindSpore modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add mindspore_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_clap import ClapConfig, ClapTextConfig, ClapAudioConfig
from modeling_clap import ClapModel, ClapTextModel, ClapAudioModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.mindspore
def test_mindspore_clap_text_config_default():
    """Test ClapTextConfig defaults in MindSpore"""
    config = ClapTextConfig()
    assert config.vocab_size == 50265
    assert config.hidden_size == 768
    assert config.projection_dim == 512

@pytest.mark.mindspore
def test_mindspore_clap_audio_config_default():
    """Test ClapAudioConfig defaults in MindSpore"""
    config = ClapAudioConfig()
    assert config.hidden_size == 768
    assert config.num_mel_bins == 64
    assert config.patch_size == 4

@pytest.mark.mindspore
def test_mindspore_clap_config_default():
    """Test ClapConfig defaults in MindSpore"""
    config = ClapConfig()
    assert config.projection_dim == 512
    assert config.text_config is not None
    assert config.audio_config is not None

# ========== Modeling Tests ==========

@pytest.fixture
def small_text_config():
    """Small text config for testing"""
    return ClapTextConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        projection_dim=32,
    )

@pytest.fixture
def small_audio_config():
    """Small audio config for testing"""
    return ClapAudioConfig(
        hidden_size=64,
        num_mel_bins=32,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        patch_size=4,
        attention_dropout=0.0,
        projection_dim=32,
    )

@pytest.mark.mindspore
def test_mindspore_clap_text_model_forward(small_text_config):
    """Test ClapTextModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    model = ClapTextModel(small_text_config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, small_text_config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_text_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_text_config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_clap_audio_model_forward(small_audio_config):
    """Test ClapAudioModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    model = ClapAudioModel(small_audio_config)
    
    batch_size = 2
    time_frames = 64
    input_features = mnp.randn(batch_size, 1, time_frames, small_audio_config.num_mel_bins).astype(mindspore.float32)
    
    outputs = model(input_features)
    
    assert outputs.pooler_output.shape == (batch_size, small_audio_config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_clap_model_forward(small_text_config, small_audio_config):
    """Test ClapModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ClapConfig(
        text_config=small_text_config,
        audio_config=small_audio_config,
        projection_dim=32,
    )
    model = ClapModel(config)
    
    batch_size = 2
    input_ids = mnp.randint(0, small_text_config.vocab_size, (batch_size, 10), dtype=mindspore.int32)
    input_features = mnp.randn(batch_size, 1, 64, small_audio_config.num_mel_bins).astype(mindspore.float32)
    
    outputs = model(input_ids=input_ids, input_features=input_features)
    
    assert outputs.text_embeds is not None
    assert outputs.audio_embeds is not None
    assert outputs.logits_per_audio.shape == (batch_size, batch_size)
    assert outputs.logits_per_text.shape == (batch_size, batch_size)
