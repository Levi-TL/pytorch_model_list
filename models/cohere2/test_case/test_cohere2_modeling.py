"""Cohere2 modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_cohere2 import Cohere2Config
from modeling_cohere2 import Cohere2Model, Cohere2ForCausalLM

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_cohere2_config_default():
    """Test Cohere2Config defaults"""
    config = Cohere2Config()
    assert config.vocab_size == 256000
    assert config.hidden_size == 8192
    assert config.num_hidden_layers == 40
    assert config.sliding_window == 4096
    assert config.logit_scale == 0.0625

@pytest.mark.pytorch
def test_cohere2_config_custom():
    """Test Cohere2Config with custom values"""
    config = Cohere2Config(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=4,
        sliding_window=1024,
    )
    assert config.vocab_size == 1000
    assert config.sliding_window == 1024

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return Cohere2Config(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        sliding_window=16,
        attention_dropout=0.0,
        layer_types=["global", "sliding"],  # Mix of attention types
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )

@pytest.mark.pytorch
def test_cohere2_model_forward(small_config):
    """Test Cohere2Model forward pass"""
    model = Cohere2Model(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_cohere2_causal_lm_forward(small_config):
    """Test Cohere2ForCausalLM forward pass"""
    model = Cohere2ForCausalLM(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)

@pytest.mark.pytorch
def test_cohere2_sliding_window(small_config):
    """Test Cohere2 sliding window attention"""
    # Ensure sliding window is configured
    assert small_config.sliding_window > 0
    assert small_config.layer_types is not None
    assert "sliding" in small_config.layer_types
    
    model = Cohere2Model(small_config)
    model.eval()
    
    # Use longer sequence than sliding window
    batch_size = 2
    seq_len = small_config.sliding_window + 5
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_cohere2_with_labels(small_config):
    """Test Cohere2ForCausalLM with labels"""
    model = Cohere2ForCausalLM(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()
    
    with torch.no_grad():
        outputs = model(input_ids, labels=labels)
    
    assert outputs.loss is not None
