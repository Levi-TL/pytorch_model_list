"""Gemma modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_gemma import GemmaConfig
from modeling_gemma import GemmaModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_gemma_config_default():
    """Test GemmaConfig defaults"""
    config = GemmaConfig()
    assert config.vocab_size == 256000
    assert config.hidden_size == 3072
    assert config.num_hidden_layers == 28
    assert config.num_attention_heads == 16
    assert config.num_key_value_heads == 16

@pytest.mark.pytorch
def test_gemma_config_custom():
    """Test GemmaConfig with custom values"""
    config = GemmaConfig(
        vocab_size=1000,
        hidden_size=512,
        num_hidden_layers=4,
        num_key_value_heads=2,  # GQA
    )
    assert config.vocab_size == 1000
    assert config.num_key_value_heads == 2

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return GemmaConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA
        head_dim=16,
        max_position_embeddings=32,
        attention_dropout=0.0,
    )

@pytest.mark.pytorch
def test_gemma_rms_norm():
    """Test Gemma RMS Norm"""
    from modeling_gemma import GemmaRMSNorm
    
    dim = 64
    rms_norm = GemmaRMSNorm(dim)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, dim)
    
    output = rms_norm(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_gemma_rotary_embedding(small_config):
    """Test Gemma rotary embeddings"""
    from modeling_gemma import GemmaRotaryEmbedding
    
    head_dim = small_config.head_dim
    rotary_emb = GemmaRotaryEmbedding(head_dim, max_position_embeddings=32)
    
    batch_size, num_heads, seq_len = 2, 4, 10
    hidden_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    
    cos, sin = rotary_emb(hidden_states, seq_len=seq_len)
    
    assert cos.shape == (1, 1, seq_len, head_dim)
    assert sin.shape == (1, 1, seq_len, head_dim)

@pytest.mark.pytorch
def test_gemma_attention(small_config):
    """Test Gemma attention with GQA"""
    from modeling_gemma import GemmaAttention
    
    attention = GemmaAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape
    # Verify GQA is used
    assert attention.num_key_value_heads < attention.num_heads

@pytest.mark.pytorch
def test_gemma_mlp(small_config):
    """Test Gemma MLP"""
    from modeling_gemma import GemmaMLP
    
    mlp = GemmaMLP(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = mlp(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_gemma_decoder_layer(small_config):
    """Test Gemma decoder layer"""
    from modeling_gemma import GemmaDecoderLayer
    
    layer = GemmaDecoderLayer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = layer(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_gemma_model_forward(small_config):
    """Test GemmaModel forward pass"""
    model = GemmaModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_gemma_with_hidden_states(small_config):
    """Test Gemma with hidden states output"""
    model = GemmaModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.num_hidden_layers + 1
