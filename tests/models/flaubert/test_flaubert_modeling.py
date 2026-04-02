"""Flaubert modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_flaubert import FlaubertConfig
from modeling_flaubert import FlaubertModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_flaubert_config_default():
    """Test FlaubertConfig defaults"""
    config = FlaubertConfig()
    assert config.vocab_size == 30145
    assert config.emb_dim == 2048
    assert config.n_layer == 12
    assert config.n_head == 16
    assert config.gelu_activation == True
    assert config.sinusoidal_embeddings == False

@pytest.mark.pytorch
def test_flaubert_config_custom():
    """Test FlaubertConfig with custom values"""
    config = FlaubertConfig(
        vocab_size=1000,
        emb_dim=256,
        n_layer=6,
        gelu_activation=False,
    )
    assert config.vocab_size == 1000
    assert config.emb_dim == 256
    assert config.gelu_activation == False

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return FlaubertConfig(
        vocab_size=100,
        emb_dim=64,
        n_layer=2,
        n_head=4,
        max_position_embeddings=32,
        dropout=0.0,
        attention_dropout=0.0,
        n_langs=1,
    )

@pytest.fixture
def small_config_pre_norm():
    """Small config with pre-norm"""
    return FlaubertConfig(
        vocab_size=100,
        emb_dim=64,
        n_layer=2,
        n_head=4,
        max_position_embeddings=32,
        pre_norm=True,
        dropout=0.0,
        attention_dropout=0.0,
    )

@pytest.fixture
def small_config_sinusoidal():
    """Small config with sinusoidal embeddings"""
    return FlaubertConfig(
        vocab_size=100,
        emb_dim=64,
        n_layer=2,
        n_head=4,
        max_position_embeddings=32,
        sinusoidal_embeddings=True,
        dropout=0.0,
        attention_dropout=0.0,
    )

@pytest.mark.pytorch
def test_flaubert_embeddings(small_config):
    """Test Flaubert embeddings"""
    from modeling_flaubert import FlaubertEmbeddings
    
    embeddings = FlaubertEmbeddings(small_config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, small_config.emb_dim)

@pytest.mark.pytorch
def test_flaubert_embeddings_sinusoidal(small_config_sinusoidal):
    """Test Flaubert embeddings with sinusoidal position encoding"""
    from modeling_flaubert import FlaubertEmbeddings
    
    embeddings = FlaubertEmbeddings(small_config_sinusoidal)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config_sinusoidal.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, small_config_sinusoidal.emb_dim)
    assert embeddings.position_embeddings is None
    assert embeddings.position_embeddings_sinusoidal is not None

@pytest.mark.pytorch
def test_flaubert_attention(small_config):
    """Test Flaubert multi-head attention"""
    from modeling_flaubert import FlaubertMultiHeadAttention
    
    attention = FlaubertMultiHeadAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.emb_dim)
    
    output = attention(hidden_states, hidden_states, hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_flaubert_transformer_block_post_norm(small_config):
    """Test Flaubert transformer block with post-norm"""
    from modeling_flaubert import FlaubertTransformerBlock
    
    block = FlaubertTransformerBlock(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.emb_dim)
    
    output = block(hidden_states)
    
    assert output.shape == hidden_states.shape
    assert block.pre_norm == False

@pytest.mark.pytorch
def test_flaubert_transformer_block_pre_norm(small_config_pre_norm):
    """Test Flaubert transformer block with pre-norm"""
    from modeling_flaubert import FlaubertTransformerBlock
    
    block = FlaubertTransformerBlock(small_config_pre_norm)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config_pre_norm.emb_dim)
    
    output = block(hidden_states)
    
    assert output.shape == hidden_states.shape
    assert block.pre_norm == True

@pytest.mark.pytorch
def test_flaubert_transformer(small_config):
    """Test Flaubert transformer"""
    from modeling_flaubert import FlaubertTransformer
    
    transformer = FlaubertTransformer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.emb_dim)
    
    output, all_hidden_states = transformer(hidden_states, output_hidden_states=True)
    
    assert output.shape == hidden_states.shape
    assert len(all_hidden_states) == small_config.n_layer + 1

@pytest.mark.pytorch
def test_flaubert_model_forward(small_config):
    """Test FlaubertModel forward pass"""
    model = FlaubertModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.emb_dim)

@pytest.mark.pytorch
def test_flaubert_with_attention_mask(small_config):
    """Test Flaubert with attention mask"""
    model = FlaubertModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.emb_dim)

@pytest.mark.pytorch
def test_flaubert_with_hidden_states(small_config):
    """Test Flaubert with hidden states output"""
    model = FlaubertModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.n_layer + 1
