"""GPT-2 modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_gpt2 import GPT2Config
from modeling_gpt2 import GPT2Model

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_gpt2_config_default():
    """Test GPT2Config defaults"""
    config = GPT2Config()
    assert config.vocab_size == 50257
    assert config.n_embd == 768
    assert config.n_layer == 12
    assert config.n_head == 12
    assert config.n_positions == 1024

@pytest.mark.pytorch
def test_gpt2_config_custom():
    """Test GPT2Config with custom values"""
    config = GPT2Config(
        vocab_size=1000,
        n_embd=256,
        n_layer=6,
        n_head=8,
    )
    assert config.vocab_size == 1000
    assert config.n_embd == 256

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return GPT2Config(
        vocab_size=100,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_positions=32,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )

@pytest.mark.pytorch
def test_gpt2_embeddings(small_config):
    """Test GPT-2 token and position embeddings"""
    model = GPT2Model(small_config)
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    # Check embeddings exist
    assert model.wte.weight.shape == (small_config.vocab_size, small_config.n_embd)
    assert model.wpe.weight.shape == (small_config.n_positions, small_config.n_embd)

@pytest.mark.pytorch
def test_gpt2_attention(small_config):
    """Test GPT-2 attention"""
    from modeling_gpt2 import GPT2Attention
    
    attention = GPT2Attention(small_config, layer_idx=0)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.n_embd)
    
    output = attention(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_gpt2_mlp(small_config):
    """Test GPT-2 MLP"""
    from modeling_gpt2 import GPT2MLP
    
    mlp = GPT2MLP(small_config)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.n_embd)
    
    output = mlp(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_gpt2_block(small_config):
    """Test GPT-2 transformer block"""
    from modeling_gpt2 import GPT2Block
    
    block = GPT2Block(small_config, layer_idx=0)
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.n_embd)
    
    output = block(hidden_states)
    
    assert output.shape == hidden_states.shape

@pytest.mark.pytorch
def test_gpt2_model_forward(small_config):
    """Test GPT2Model forward pass"""
    model = GPT2Model(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.n_embd)

@pytest.mark.pytorch
def test_gpt2_with_position_ids(small_config):
    """Test GPT-2 with custom position ids"""
    model = GPT2Model(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    position_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0).expand(batch_size, -1)
    
    with torch.no_grad():
        outputs = model(input_ids, position_ids=position_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.n_embd)

@pytest.mark.pytorch
def test_gpt2_with_hidden_states(small_config):
    """Test GPT-2 with hidden states output"""
    model = GPT2Model(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.n_layer + 1
