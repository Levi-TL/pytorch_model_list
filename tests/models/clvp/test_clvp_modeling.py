"""CLVP modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_clvp import ClvpConfig, ClvpEncoderConfig
from modeling_clvp import ClvpModel, ClvpEncoder

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_clvp_encoder_config_default():
    """Test ClvpEncoderConfig defaults"""
    config = ClvpEncoderConfig()
    assert config.vocab_size == 256
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 20
    assert config.num_attention_heads == 12
    assert config.use_rotary_embedding == True

@pytest.mark.pytorch
def test_clvp_config_default():
    """Test ClvpConfig defaults"""
    config = ClvpConfig()
    assert config.projection_dim == 768
    assert config.logit_scale_init_value == 2.6592
    assert config.text_config is not None
    assert config.speech_config is not None

# ========== Modeling Tests ==========

@pytest.fixture
def small_encoder_config():
    """Small encoder config for testing"""
    return ClvpEncoderConfig(
        vocab_size=50,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        projection_dim=32,
        attention_dropout=0.0,
        dropout=0.0,
    )

@pytest.mark.pytorch
def test_clvp_encoder_forward(small_encoder_config):
    """Test ClvpEncoder forward pass"""
    model = ClvpEncoder(small_encoder_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_encoder_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_encoder_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_encoder_config.projection_dim)

@pytest.mark.pytorch
def test_clvp_model_forward(small_encoder_config):
    """Test ClvpModel forward pass"""
    config = ClvpConfig(
        text_config=small_encoder_config,
        speech_config=small_encoder_config,
        projection_dim=32,
    )
    model = ClvpModel(config)
    model.eval()
    
    batch_size = 2
    input_ids = torch.randint(0, small_encoder_config.vocab_size, (batch_size, 10))
    speech_ids = torch.randint(0, small_encoder_config.vocab_size, (batch_size, 10))
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, speech_ids=speech_ids)
    
    assert outputs.text_embeds is not None
    assert outputs.speech_embeds is not None
    assert outputs.logits_per_text.shape == (batch_size, batch_size)
    assert outputs.logits_per_speech.shape == (batch_size, batch_size)
    
    # Check embeddings are normalized
    assert torch.allclose(outputs.text_embeds.norm(dim=-1), torch.ones(batch_size), atol=1e-5)
    assert torch.allclose(outputs.speech_embeds.norm(dim=-1), torch.ones(batch_size), atol=1e-5)

@pytest.mark.pytorch
def test_clvp_text_only(small_encoder_config):
    """Test ClvpModel with text only"""
    config = ClvpConfig(
        text_config=small_encoder_config,
        speech_config=small_encoder_config,
    )
    model = ClvpModel(config)
    model.eval()
    
    input_ids = torch.randint(0, small_encoder_config.vocab_size, (2, 10))
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids)
    
    assert outputs.text_embeds is not None
    assert outputs.speech_embeds is None
    assert outputs.logits_per_text is None

@pytest.mark.pytorch
def test_clvp_speech_only(small_encoder_config):
    """Test ClvpModel with speech only"""
    config = ClvpConfig(
        text_config=small_encoder_config,
        speech_config=small_encoder_config,
    )
    model = ClvpModel(config)
    model.eval()
    
    speech_ids = torch.randint(0, small_encoder_config.vocab_size, (2, 10))
    
    with torch.no_grad():
        outputs = model(speech_ids=speech_ids)
    
    assert outputs.text_embeds is None
    assert outputs.speech_embeds is not None
    assert outputs.logits_per_speech is None

@pytest.mark.pytorch
def test_clvp_encoder_different_pooling(small_encoder_config):
    """Test ClvpEncoder with different pooling strategies"""
    for summary_type in ["mean", "last", "first"]:
        config = ClvpEncoderConfig(**small_encoder_config.__dict__)
        config.summary_type = summary_type
        
        model = ClvpEncoder(config)
        model.eval()
        
        input_ids = torch.randint(0, config.vocab_size, (2, 10))
        
        with torch.no_grad():
            outputs = model(input_ids)
        
        assert outputs.pooler_output.shape == (2, config.projection_dim)
