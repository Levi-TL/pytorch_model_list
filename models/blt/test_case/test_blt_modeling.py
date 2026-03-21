"""BLT modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_blt import BltConfig
from modeling_blt import BltModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_blt_config_default():
    """Test BltConfig defaults"""
    config = BltConfig()
    assert config.vocab_size == 260
    assert config.hidden_size == 1024
    assert config.num_attention_heads == 16
    assert config.num_hidden_layers == 8

@pytest.mark.pytorch
def test_blt_config_custom():
    """Test BltConfig with custom values"""
    config = BltConfig(
        vocab_size=128,
        hidden_size=256,
        num_hidden_layers=4,
    )
    assert config.vocab_size == 128
    assert config.hidden_size == 256

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return BltConfig(
        vocab_size=64,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=128,
        max_position_embeddings=32,
        dropout=0.0,
    )

@pytest.mark.pytorch
def test_blt_rms_norm(small_config):
    """Test BLT RMS Norm"""
    from modeling_blt import BltRMSNorm
    
    rms_norm = BltRMSNorm(small_config.hidden_size, eps=small_config.rms_norm_eps)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = rms_norm(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_blt_mlp(small_config):
    """Test BLT MLP"""
    from modeling_blt import BltMLP
    
    mlp = BltMLP(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = mlp(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_blt_attention(small_config):
    """Test BLT attention"""
    from modeling_blt import BltAttention
    
    attention = BltAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_blt_decoder_layer(small_config):
    """Test BLT decoder layer"""
    from modeling_blt import BltDecoderLayer
    
    layer = BltDecoderLayer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = layer(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_blt_model_forward(small_config):
    """Test BltModel forward pass"""
    model = BltModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_blt_with_hidden_states(small_config):
    """Test BLT with hidden states output"""
    model = BltModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.num_hidden_layers + 1
