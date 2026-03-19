"""CLAP modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_clap import ClapConfig, ClapTextConfig, ClapAudioConfig
from modeling_clap import ClapModel, ClapTextModel, ClapAudioModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_clap_text_config_default():
    """Test ClapTextConfig defaults"""
    config = ClapTextConfig()
    assert config.vocab_size == 50265
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.projection_dim == 512
    assert config.projection_hidden_act == "relu"

@pytest.mark.pytorch
def test_clap_audio_config_default():
    """Test ClapAudioConfig defaults"""
    config = ClapAudioConfig()
    assert config.hidden_size == 768
    assert config.num_mel_bins == 64
    assert config.patch_size == 4
    assert config.projection_dim == 512

@pytest.mark.pytorch
def test_clap_config_default():
    """Test ClapConfig defaults"""
    config = ClapConfig()
    assert config.projection_dim == 512
    assert config.logit_scale_init_value == 2.6592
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

@pytest.mark.pytorch
def test_clap_text_model_forward(small_text_config):
    """Test ClapTextModel forward pass"""
    model = ClapTextModel(small_text_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_text_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_text_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_text_config.hidden_size)

@pytest.mark.pytorch
def test_clap_audio_model_forward(small_audio_config):
    """Test ClapAudioModel forward pass with spectrogram input"""
    model = ClapAudioModel(small_audio_config)
    model.eval()
    
    batch_size = 2
    time_frames = 64
    # Spectrogram: (batch, 1, time_frames, num_mel_bins)
    input_features = torch.randn(batch_size, 1, time_frames, small_audio_config.num_mel_bins)
    
    with torch.no_grad():
        outputs = model(input_features)
    
    # Check output shapes
    assert outputs.pooler_output.shape == (batch_size, small_audio_config.hidden_size)

@pytest.mark.pytorch
def test_clap_model_forward(small_text_config, small_audio_config):
    """Test ClapModel forward pass (audio-text contrastive)"""
    config = ClapConfig(
        text_config=small_text_config,
        audio_config=small_audio_config,
        projection_dim=32,
    )
    model = ClapModel(config)
    model.eval()
    
    batch_size = 2
    input_ids = torch.randint(0, small_text_config.vocab_size, (batch_size, 10))
    input_features = torch.randn(batch_size, 1, 64, small_audio_config.num_mel_bins)
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, input_features=input_features)
    
    assert outputs.text_embeds is not None
    assert outputs.audio_embeds is not None
    assert outputs.logits_per_audio.shape == (batch_size, batch_size)
    assert outputs.logits_per_text.shape == (batch_size, batch_size)
    
    # Check embeddings are normalized
    assert torch.allclose(outputs.text_embeds.norm(dim=-1), torch.ones(batch_size), atol=1e-5)
    assert torch.allclose(outputs.audio_embeds.norm(dim=-1), torch.ones(batch_size), atol=1e-5)

@pytest.mark.pytorch
def test_clap_text_only(small_text_config, small_audio_config):
    """Test ClapModel with text only"""
    config = ClapConfig(
        text_config=small_text_config,
        audio_config=small_audio_config,
    )
    model = ClapModel(config)
    model.eval()
    
    input_ids = torch.randint(0, small_text_config.vocab_size, (2, 10))
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids)
    
    assert outputs.text_embeds is not None
    assert outputs.audio_embeds is None
    assert outputs.logits_per_audio is None

@pytest.mark.pytorch
def test_clap_audio_only(small_text_config, small_audio_config):
    """Test ClapModel with audio only"""
    config = ClapConfig(
        text_config=small_text_config,
        audio_config=small_audio_config,
    )
    model = ClapModel(config)
    model.eval()
    
    input_features = torch.randn(2, 1, 64, small_audio_config.num_mel_bins)
    
    with torch.no_grad():
        outputs = model(input_features=input_features)
    
    assert outputs.text_embeds is None
    assert outputs.audio_embeds is not None
    assert outputs.logits_per_audio is None
