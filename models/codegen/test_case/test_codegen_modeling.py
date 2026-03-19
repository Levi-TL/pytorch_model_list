"""CodeGen modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_codegen import CodeGenConfig
from modeling_codegen import CodeGenModel, CodeGenForCausalLM

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_codegen_config_default():
    """Test CodeGenConfig defaults"""
    config = CodeGenConfig()
    assert config.vocab_size == 50400
    assert config.n_embd == 4096
    assert config.n_layer == 28
    assert config.n_head == 16
    assert config.rotary_dim == 64
    assert config.n_positions == 2048

@pytest.mark.pytorch
def test_codegen_config_custom():
    """Test CodeGenConfig with custom values"""
    config = CodeGenConfig(
        vocab_size=1000,
        n_embd=128,
        n_layer=2,
        n_head=4,
        rotary_dim=32,
    )
    assert config.vocab_size == 1000
    assert config.n_embd == 128
    assert config.n_layer == 2

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return CodeGenConfig(
        vocab_size=100,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_positions=128,
        rotary_dim=16,
        n_inner=128,
        embd_pdrop=0.0,
        resid_pdrop=0.0,
        attn_pdrop=0.0,
    )

@pytest.mark.pytorch
def test_codegen_model_forward(small_config):
    """Test CodeGenModel forward pass"""
    model = CodeGenModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.n_embd)

@pytest.mark.pytorch
def test_codegen_causal_lm_forward(small_config):
    """Test CodeGenForCausalLM forward pass"""
    model = CodeGenForCausalLM(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)

@pytest.mark.pytorch
def test_codegen_causal_lm_with_labels(small_config):
    """Test CodeGenForCausalLM with labels (loss computation)"""
    model = CodeGenForCausalLM(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    labels = input_ids.clone()
    
    with torch.no_grad():
        outputs = model(input_ids, labels=labels)
    
    assert outputs.loss is not None
    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)

@pytest.mark.pytorch
def test_codegen_generation(small_config):
    """Test CodeGen basic generation capability"""
    model = CodeGenForCausalLM(small_config)
    model.eval()
    
    batch_size = 2
    prompt_length = 5
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, prompt_length))
    
    with torch.no_grad():
        outputs = model(input_ids)
        logits = outputs.logits
        next_token_logits = logits[:, -1, :]
        next_tokens = torch.argmax(next_token_logits, dim=-1)
    
    assert next_tokens.shape == (batch_size,)
    assert torch.all(next_tokens >= 0) and torch.all(next_tokens < small_config.vocab_size)
