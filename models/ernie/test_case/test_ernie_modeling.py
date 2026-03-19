"""ERNIE modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_ernie import ErnieConfig
from modeling_ernie import ErnieModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_ernie_config_default():
    """Test ErnieConfig defaults"""
    config = ErnieConfig()
    assert config.vocab_size == 30522
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12
    assert config.use_task_id == False

@pytest.mark.pytorch
def test_ernie_config_custom():
    """Test ErnieConfig with custom values"""
    config = ErnieConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=6,
        use_task_id=True,
    )
    assert config.vocab_size == 1000
    assert config.use_task_id == True

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return ErnieConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )

@pytest.fixture
def small_config_with_task():
    """Small config with task type for testing"""
    return ErnieConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        use_task_id=True,
        task_type_vocab_size=3,
    )

@pytest.mark.pytorch
def test_ernie_embeddings(small_config):
    """Test ERNIE embeddings"""
    from modeling_ernie import ErnieEmbeddings
    
    embeddings = ErnieEmbeddings(small_config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)
    assert embeddings.use_task_id == False

@pytest.mark.pytorch
def test_ernie_embeddings_with_task_type(small_config_with_task):
    """Test ERNIE embeddings with task type"""
    from modeling_ernie import ErnieEmbeddings
    
    embeddings = ErnieEmbeddings(small_config_with_task)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config_with_task.vocab_size, (batch_size, seq_len))
    task_type_ids = torch.randint(0, small_config_with_task.task_type_vocab_size, (batch_size, seq_len))
    
    output = embeddings(input_ids, task_type_ids=task_type_ids)
    
    assert output.shape == (batch_size, seq_len, small_config_with_task.hidden_size)
    assert embeddings.use_task_id == True
    assert embeddings.task_type_embeddings is not None

@pytest.mark.pytorch
def test_ernie_attention(small_config):
    """Test ERNIE self-attention"""
    from modeling_ernie import ErnieSelfAttention
    
    attention = ErnieSelfAttention(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_ernie_layer(small_config):
    """Test ERNIE layer"""
    from modeling_ernie import ErnieLayer
    
    layer = ErnieLayer(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = layer(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_ernie_encoder(small_config):
    """Test ERNIE encoder"""
    from modeling_ernie import ErnieEncoder
    
    encoder = ErnieEncoder(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output, all_hidden_states = encoder(hidden_states, output_hidden_states=True)
    
    assert output.shape == hidden_states.shape
    assert len(all_hidden_states) == small_config.num_hidden_layers + 1

@pytest.mark.pytorch
def test_ernie_pooler(small_config):
    """Test ERNIE pooler"""
    from modeling_ernie import ErniePooler
    
    pooler = ErniePooler(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    output = pooler(hidden_states)
    
    assert output.shape == (batch_size, small_config.hidden_size)

@pytest.mark.pytorch
def test_ernie_model_forward(small_config):
    """Test ErnieModel forward pass"""
    model = ErnieModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, small_config.hidden_size)

@pytest.mark.pytorch
def test_ernie_with_attention_mask(small_config):
    """Test ERNIE with attention mask"""
    model = ErnieModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[:, 5:] = 0
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_ernie_with_token_types(small_config):
    """Test ERNIE with token type ids"""
    model = ErnieModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    token_type_ids = torch.randint(0, small_config.type_vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, token_type_ids=token_type_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_ernie_with_task_type(small_config_with_task):
    """Test ERNIE with task type ids"""
    model = ErnieModel(small_config_with_task)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config_with_task.vocab_size, (batch_size, seq_len))
    task_type_ids = torch.randint(0, small_config_with_task.task_type_vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, task_type_ids=task_type_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config_with_task.hidden_size)
