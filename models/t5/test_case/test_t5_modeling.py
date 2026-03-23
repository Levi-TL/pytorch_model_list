"""T5 modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_t5 import T5Config
from modeling_t5 import T5Model

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_t5_config_default():
    """Test T5Config defaults"""
    config = T5Config()
    assert config.vocab_size == 32128
    assert config.d_model == 512
    assert config.num_layers == 6
    assert config.num_heads == 8
    assert config.d_ff == 2048

@pytest.mark.pytorch
def test_t5_config_custom():
    """Test T5Config with custom values"""
    config = T5Config(
        vocab_size=1000,
        d_model=256,
        num_layers=4,
        num_heads=4,
    )
    assert config.vocab_size == 1000
    assert config.d_model == 256

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return T5Config(
        vocab_size=100,
        d_model=64,
        d_kv=16,
        d_ff=128,
        num_layers=2,
        num_heads=4,
        dropout_rate=0.0,
    )

@pytest.mark.pytorch
def test_t5_layer_norm(small_config):
    """Test T5 Layer Norm"""
    from modeling_t5 import T5LayerNorm
    
    layer_norm = T5LayerNorm(small_config.d_model, eps=small_config.layer_norm_epsilon)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.d_model)
    
    output = layer_norm(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_t5_attention(small_config):
    """Test T5 attention"""
    from modeling_t5 import T5Attention
    
    attention = T5Attention(small_config, has_relative_attention_bias=False)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.d_model)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_t5_ffn(small_config):
    """Test T5 FFN"""
    from modeling_t5 import T5DenseActDense
    
    ffn = T5DenseActDense(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.d_model)
    
    output = ffn(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_t5_encoder_block(small_config):
    """Test T5 encoder block"""
    from modeling_t5 import T5Block
    
    block = T5Block(small_config, has_relative_attention_bias=False)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.d_model)
    
    output = block(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_t5_encoder(small_config):
    """Test T5 encoder"""
    from modeling_t5 import T5Encoder
    
    encoder = T5Encoder(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.d_model)
    
    output, all_hidden_states = encoder(hidden_states, output_hidden_states=True)
    
    assert output.shape == hidden_states.shape
    assert len(all_hidden_states) == small_config.num_layers + 1

@pytest.mark.pytorch
def test_t5_model_forward(small_config):
    """Test T5Model forward pass"""
    model = T5Model(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    decoder_input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, decoder_input_ids=decoder_input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.d_model)
    assert outputs.encoder_last_hidden_state.shape == (batch_size, seq_len, small_config.d_model)

@pytest.mark.pytorch
def test_t5_with_hidden_states(small_config):
    """Test T5 with hidden states output"""
    model = T5Model(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    decoder_input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, decoder_input_ids=decoder_input_ids, output_hidden_states=True)
    
    assert outputs.encoder_hidden_states is not None
    assert outputs.decoder_hidden_states is not None
    assert len(outputs.encoder_hidden_states) == small_config.num_layers + 1
