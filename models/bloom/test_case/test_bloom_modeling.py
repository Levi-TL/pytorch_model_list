"""Bloom modeling tests (includes config tests per skill spec)"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_bloom import BloomConfig
from modeling_bloom import BloomModel, BloomForCausalLM, BloomAttention, BloomMLP, BloomBlock

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_bloom_config_default():
    """Test BloomConfig defaults"""
    config = BloomConfig()
    assert config.vocab_size == 250880
    assert config.hidden_size == 64
    assert config.n_layer == 2
    assert config.n_head == 8

@pytest.mark.pytorch
def test_bloom_config_custom():
    """Test custom config values"""
    config = BloomConfig(
        vocab_size=1000,
        hidden_size=512,
        n_layer=4,
        n_head=16,
    )
    assert config.vocab_size == 1000
    assert config.hidden_size == 512
    assert config.n_layer == 4
    assert config.n_head == 16

@pytest.mark.pytorch
def test_bloom_config_save_load(tmp_path):
    """Test config save and load"""
    config = BloomConfig(hidden_size=256, n_layer=3)
    save_dir = tmp_path / "bloom_config"
    config.save_pretrained(save_dir)
    
    loaded = BloomConfig.from_pretrained(save_dir)
    assert loaded.hidden_size == 256
    assert loaded.n_layer == 3

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return BloomConfig(
        vocab_size=100,
        hidden_size=64,
        n_layer=2,
        n_head=4,
        hidden_dropout=0.0,
        attention_dropout=0.0,
    )

@pytest.mark.pytorch
def test_bloom_model_forward(small_config):
    """Test BloomModel forward pass"""
    model = BloomModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bloom_causal_lm_forward(small_config):
    """Test BloomForCausalLM forward"""
    model = BloomForCausalLM(small_config)
    model.eval()
    
    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)

@pytest.mark.pytorch
def test_bloom_attention(small_config):
    """Test BloomAttention"""
    attn = BloomAttention(small_config)
    attn.eval()
    
    batch_size, seq_len = 2, 8
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    residual = hidden_states.clone()
    
    # Create attention mask (no mask) and alibi
    attention_mask = None
    alibi = torch.randn(batch_size * small_config.n_head, 1, seq_len)
    
    with torch.no_grad():
        output = attn(hidden_states, residual, attention_mask, alibi)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bloom_mlp(small_config):
    """Test BloomMLP"""
    mlp = BloomMLP(small_config)
    mlp.eval()
    
    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    residual = hidden_states.clone()
    
    with torch.no_grad():
        output = mlp(hidden_states, residual)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bloom_block(small_config):
    """Test BloomBlock"""
    block = BloomBlock(small_config, layer_number=0)
    block.eval()
    
    batch_size, seq_len = 2, 8
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)
    
    # Create alibi (no attention mask for simplicity)
    alibi = torch.randn(batch_size * small_config.n_head, 1, seq_len)
    
    with torch.no_grad():
        output = block(hidden_states, None, alibi)
    
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)

@pytest.mark.pytorch
def test_bloom_loss_with_labels(small_config):
    """Test loss computation with labels"""
    model = BloomForCausalLM(small_config)
    model.train()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    labels = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    outputs = model(input_ids, labels=labels)
    
    assert outputs.loss is not None
    assert outputs.loss.shape == ()
