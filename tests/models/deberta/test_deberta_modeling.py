"""DeBERTa modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_deberta import DebertaConfig
from modeling_deberta import DebertaModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_deberta_config_default():
    """Test DebertaConfig defaults"""
    config = DebertaConfig()
    assert config.vocab_size == 50265
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12
    assert config.relative_attention == False

@pytest.mark.pytorch
def test_deberta_config_custom():
    """Test DebertaConfig with custom values"""
    config = DebertaConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=6,
        relative_attention=True,
    )
    assert config.vocab_size == 1000
    assert config.relative_attention == True

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return DebertaConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        type_vocab_size=2,
    )

@pytest.mark.pytorch
def test_deberta_embeddings(small_config):
    """Test DeBERTa embeddings"""
    from modeling_deberta import DebertaEmbeddings
    
    embeddings = DebertaEmbeddings(small_config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_deberta_attention(small_config):
    """Test DeBERTa attention"""
    from modeling_deberta import DebertaAttention
    
    attention = DebertaAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_deberta_layer(small_config):
    """Test DeBERTa layer"""
    from modeling_deberta import DebertaLayer
    
    layer = DebertaLayer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = layer(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_deberta_encoder(small_config):
    """Test DeBERTa encoder"""
    from modeling_deberta import DebertaEncoder
    
    encoder = DebertaEncoder(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output, all_hidden_states = encoder(hidden_states, output_hidden_states=True)
    
    assert output.shape == hidden_states.shape
    assert len(all_hidden_states) == small_config.num_hidden_layers + 1

@pytest.mark.pytorch
def test_deberta_model_forward(small_config):
    """Test DeBERTaModel forward pass"""
    model = DebertaModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_config.hidden_size)

@pytest.mark.pytorch
def test_deberta_with_attention_mask(small_config):
    """Test DeBERTa with attention mask"""
    model = DebertaModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0  # Mask out second half
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_deberta_with_token_types(small_config):
    """Test DeBERTa with token type ids"""
    model = DebertaModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, small_config.type_vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, token_type_ids=token_type_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)
