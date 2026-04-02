"""ELECTRA modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_electra import ElectraConfig
from modeling_electra import ElectraModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_electra_config_default():
    """Test ElectraConfig defaults"""
    config = ElectraConfig()
    assert config.vocab_size == 30522
    assert config.embedding_size == 128
    assert config.hidden_size == 256
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 4

@pytest.mark.pytorch
def test_electra_config_custom():
    """Test ElectraConfig with custom values"""
    config = ElectraConfig(
        vocab_size=1000,
        embedding_size=64,
        hidden_size=128,
        num_hidden_layers=6,
    )
    assert config.vocab_size == 1000
    assert config.embedding_size == 64

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return ElectraConfig(
        vocab_size=100,
        embedding_size=32,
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
def test_electra_embeddings(small_config):
    """Test ELECTRA embeddings with projection"""
    from modeling_electra import ElectraEmbeddings
    
    embeddings = ElectraEmbeddings(small_config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    # Output should be projected to hidden_size
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_electra_embeddings_without_projection():
    """Test ELECTRA embeddings without projection (embedding_size == hidden_size)"""
    from modeling_electra import ElectraEmbeddings
    
    config = ElectraConfig(
        vocab_size=100,
        embedding_size=64,
        hidden_size=64,  # Same as embedding_size
        type_vocab_size=2,
    )
    embeddings = ElectraEmbeddings(config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, config.hidden_size)
    assert embeddings.embedding_projection is None

@pytest.mark.pytorch
def test_electra_attention(small_config):
    """Test ELECTRA self-attention"""
    from modeling_electra import ElectraSelfAttention
    
    attention = ElectraSelfAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_electra_layer(small_config):
    """Test ELECTRA layer"""
    from modeling_electra import ElectraLayer
    
    layer = ElectraLayer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = layer(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_electra_encoder(small_config):
    """Test ELECTRA encoder"""
    from modeling_electra import ElectraEncoder
    
    encoder = ElectraEncoder(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output, all_hidden_states = encoder(hidden_states, output_hidden_states=True)
    
    assert output.shape == hidden_states.shape
    assert len(all_hidden_states) == small_config.num_hidden_layers + 1

@pytest.mark.pytorch
def test_electra_model_forward(small_config):
    """Test ElectraModel forward pass"""
    model = ElectraModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_config.hidden_size)

@pytest.mark.pytorch
def test_electra_with_attention_mask(small_config):
    """Test ELECTRA with attention mask"""
    model = ElectraModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_electra_with_token_types(small_config):
    """Test ELECTRA with token type ids"""
    model = ElectraModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, small_config.type_vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, token_type_ids=token_type_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)
