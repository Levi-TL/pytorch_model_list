"""Bamba modeling tests"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_bamba import BambaConfig
from modeling_bamba import BambaModel, BambaForCausalLM, BambaAttention, BambaMLP, BambaDecoderLayer


@pytest.fixture
def small_config():
    """Small config for testing"""
    return BambaConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=512,
        max_position_embeddings=1024,
    )


@pytest.mark.pytorch
def test_bamba_model_forward(small_config):
    """Test BambaModel forward pass"""
    model = BambaModel(small_config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bamba_causal_lm_forward(small_config):
    """Test BambaForCausalLM forward pass"""
    model = BambaForCausalLM(small_config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)


@pytest.mark.pytorch
def test_bamba_attention(small_config):
    """Test BambaAttention layer"""
    attn = BambaAttention(small_config, layer_idx=0)
    attn.eval()

    batch_size, seq_len = 2, 8  # seq_len must be compatible with head_dim for RoPE
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)

    with torch.no_grad():
        output, _ = attn(hidden_states)

    assert output.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bamba_mlp(small_config):
    """Test BambaMLP layer"""
    mlp = BambaMLP(small_config)
    mlp.eval()

    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)

    with torch.no_grad():
        output = mlp(hidden_states)

    assert output.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bamba_decoder_layer(small_config):
    """Test BambaDecoderLayer"""
    layer = BambaDecoderLayer(small_config, layer_idx=0)
    layer.eval()

    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)

    with torch.no_grad():
        output, _ = layer(hidden_states)

    assert output.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bamba_with_cache(small_config):
    """Test Bamba with cache (attention layer only) - simplified"""
    config_with_attn = BambaConfig(
        vocab_size=100,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,  # Use same number to simplify
        intermediate_size=256,
        max_position_embeddings=1024,
        attn_layer_indices=[0],  # Make layer 0 use attention
    )
    model = BambaModel(config_with_attn)
    model.eval()

    batch_size, seq_len = 1, 4  # Same as num_heads for simplicity
    input_ids = torch.randint(0, config_with_attn.vocab_size, (batch_size, seq_len))

    # Test with cache enabled
    with torch.no_grad():
        outputs = model(input_ids, use_cache=True)

    # Check cache is returned
    assert outputs.past_key_values is not None
    assert len(outputs.past_key_values) == config_with_attn.num_hidden_layers
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config_with_attn.hidden_size)


@pytest.mark.pytorch
def test_bamba_generation(small_config):
    """Test basic generation"""
    model = BambaForCausalLM(small_config)
    model.eval()

    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        generated = model.generate(input_ids, max_new_tokens=3)

    assert generated.shape == (batch_size, seq_len + 3)


@pytest.mark.pytorch
def test_bamba_loss_with_labels(small_config):
    """Test loss computation with labels"""
    model = BambaForCausalLM(small_config)
    model.train()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    labels = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))

    outputs = model(input_ids, labels=labels)

    assert outputs.loss is not None
    assert outputs.loss.shape == ()  # scalar
    assert outputs.loss.item() > 0
