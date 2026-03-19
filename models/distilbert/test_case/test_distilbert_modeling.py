"""DistilBERT modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_distilbert import DistilBertConfig
from modeling_distilbert import DistilBertModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_distilbert_config_default():
    """Test DistilBertConfig defaults"""
    config = DistilBertConfig()
    assert config.vocab_size == 30522
    assert config.dim == 768
    assert config.n_layers == 6
    assert config.n_heads == 12
    assert config.sinusoidal_pos_embds == False

@pytest.mark.pytorch
def test_distilbert_config_custom():
    """Test DistilBertConfig with custom values"""
    config = DistilBertConfig(
        vocab_size=1000,
        dim=256,
        n_layers=4,
        n_heads=8,
    )
    assert config.vocab_size == 1000
    assert config.dim == 256
    assert config.n_layers == 4

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return DistilBertConfig(
        vocab_size=100,
        dim=64,
        n_layers=2,
        n_heads=4,
        hidden_dim=128,
        max_position_embeddings=32,
        dropout=0.0,
        attention_dropout=0.0,
    )

@pytest.mark.pytorch
def test_distilbert_embeddings(small_config):
    """Test DistilBERT embeddings"""
    from modeling_distilbert import Embeddings
    
    embeddings = Embeddings(small_config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, small_config.dim)

@pytest.mark.pytorch
def test_distilbert_attention(small_config):
    """Test DistilBERT multi-head self-attention"""
    from modeling_distilbert import MultiHeadSelfAttention
    
    attention = MultiHeadSelfAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.dim)
    
    output = attention(hidden_states, hidden_states, hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_distilbert_ffn(small_config):
    """Test DistilBERT feed-forward network"""
    from modeling_distilbert import FFN
    
    ffn = FFN(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.dim)
    
    output = ffn(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_distilbert_transformer_block(small_config):
    """Test DistilBERT transformer block"""
    from modeling_distilbert import TransformerBlock
    
    block = TransformerBlock(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.dim)
    
    output = block(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_distilbert_transformer(small_config):
    """Test DistilBERT transformer encoder"""
    from modeling_distilbert import Transformer
    
    transformer = Transformer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.dim)
    
    output, all_hidden_states = transformer(hidden_states, output_hidden_states=True)
    
    assert output.shape == hidden_states.shape
    assert len(all_hidden_states) == small_config.n_layers + 1

@pytest.mark.pytorch
def test_distilbert_model_forward(small_config):
    """Test DistilBertModel forward pass"""
    model = DistilBertModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.dim)

@pytest.mark.pytorch
def test_distilbert_with_attention_mask(small_config):
    """Test DistilBERT with attention mask"""
    model = DistilBertModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.dim)

@pytest.mark.pytorch
def test_distilbert_with_hidden_states(small_config):
    """Test DistilBERT with hidden states output"""
    model = DistilBertModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.n_layers + 1
