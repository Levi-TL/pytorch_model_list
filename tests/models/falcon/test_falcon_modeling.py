"""Falcon modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_falcon import FalconConfig
from modeling_falcon import FalconModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_falcon_config_default():
    """Test FalconConfig defaults"""
    config = FalconConfig()
    assert config.vocab_size == 65024
    assert config.hidden_size == 4544
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 71
    assert config.multi_query == True
    assert config.parallel_attn == True

@pytest.mark.pytorch
def test_falcon_config_custom():
    """Test FalconConfig with custom values"""
    config = FalconConfig(
        vocab_size=1000,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
        multi_query=False,
    )
    assert config.vocab_size == 1000
    assert config.multi_query == False

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return FalconConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_kv_heads=2,  # GQA
        ffn_hidden_size=128,
        max_position_embeddings=32,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )

@pytest.fixture
def small_config_no_parallel():
    """Small config without parallel attention"""
    return FalconConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        ffn_hidden_size=128,
        max_position_embeddings=32,
        parallel_attn=False,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )

@pytest.mark.pytorch
def test_falcon_rotary_embedding(small_config):
    """Test Falcon rotary embeddings"""
    from modeling_falcon import FalconRotaryEmbedding
    
    head_dim = small_config.hidden_size // small_config.num_attention_heads
    rotary_emb = FalconRotaryEmbedding(head_dim, max_position_embeddings=32)
    
    batch_size, num_heads, seq_len = 2, 4, 10
    hidden_states = torch.randn(batch_size, num_heads, seq_len, head_dim)
    
    cos, sin = rotary_emb(hidden_states, seq_len=seq_len)
    
    assert cos.shape == (1, 1, seq_len, head_dim)
    assert sin.shape == (1, 1, seq_len, head_dim)

@pytest.mark.pytorch
def test_falcon_attention(small_config):
    """Test Falcon attention with GQA"""
    from modeling_falcon import FalconAttention, FalconRotaryEmbedding
    
    attention = FalconAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    # Position embeddings
    head_dim = small_config.hidden_size // small_config.num_attention_heads
    rotary_emb = FalconRotaryEmbedding(head_dim, max_position_embeddings=32)
    position_embeddings = rotary_emb(hidden_states, seq_len=seq_len)
    
    output = attention(hidden_states, position_embeddings=position_embeddings)
    
    assert output.shape == hidden_states.shape
    # Verify GQA is used
    assert attention.num_kv_heads < attention.num_heads

@pytest.mark.pytorch
def test_falcon_mlp(small_config):
    """Test Falcon MLP"""
    from modeling_falcon import FalconMLP
    
    mlp = FalconMLP(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = mlp(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_falcon_decoder_layer(small_config):
    """Test Falcon decoder layer with parallel attention"""
    from modeling_falcon import FalconDecoderLayer
    
    layer = FalconDecoderLayer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    # Position embeddings
    head_dim = small_config.hidden_size // small_config.num_attention_heads
    from modeling_falcon import FalconRotaryEmbedding
    rotary_emb = FalconRotaryEmbedding(head_dim, max_position_embeddings=32)
    position_embeddings = rotary_emb(hidden_states, seq_len=seq_len)
    
    output = layer(hidden_states, position_embeddings=position_embeddings)
    
    assert output.shape == hidden_states.shape
    assert layer.parallel_attn == True

@pytest.mark.pytorch
def test_falcon_decoder_layer_sequential(small_config_no_parallel):
    """Test Falcon decoder layer with sequential attention"""
    from modeling_falcon import FalconDecoderLayer
    
    layer = FalconDecoderLayer(small_config_no_parallel)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config_no_parallel.hidden_size)
    
    # Position embeddings
    head_dim = small_config_no_parallel.hidden_size // small_config_no_parallel.num_attention_heads
    from modeling_falcon import FalconRotaryEmbedding
    rotary_emb = FalconRotaryEmbedding(head_dim, max_position_embeddings=32)
    position_embeddings = rotary_emb(hidden_states, seq_len=seq_len)
    
    output = layer(hidden_states, position_embeddings=position_embeddings)
    
    assert output.shape == hidden_states.shape
    assert layer.parallel_attn == False
    assert hasattr(layer, 'post_attention_layernorm')

@pytest.mark.pytorch
def test_falcon_model_forward(small_config):
    """Test FalconModel forward pass"""
    model = FalconModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_falcon_with_attention_mask(small_config):
    """Test Falcon with attention mask"""
    model = FalconModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_falcon_with_hidden_states(small_config):
    """Test Falcon with hidden states output"""
    model = FalconModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.num_hidden_layers + 1
