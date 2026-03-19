"""Bark modeling tests (includes config tests per skill spec)"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_bark import (
    BarkSubModelConfig, BarkSemanticConfig,
    BarkCoarseConfig, BarkFineConfig, BarkConfig
)
from modeling_bark import (
    BarkModel, BarkSemanticModel, BarkCoarseModel,
    BarkFineModel, BarkSelfAttention, BarkMLP, BarkBlock
)


# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_bark_submodel_config_default():
    """Test BarkSubModelConfig defaults"""
    config = BarkSubModelConfig()
    assert config.block_size == 1024
    assert config.input_vocab_size == 10048
    assert config.output_vocab_size == 10048
    assert config.num_layers == 12
    assert config.num_heads == 12
    assert config.hidden_size == 768


@pytest.mark.pytorch
def test_bark_semantic_config():
    """Test BarkSemanticConfig"""
    config = BarkSemanticConfig()
    assert config.model_type == "semantic"
    assert config.block_size == 1024


@pytest.mark.pytorch
def test_bark_coarse_config():
    """Test BarkCoarseConfig"""
    config = BarkCoarseConfig()
    assert config.model_type == "coarse_acoustics"


@pytest.mark.pytorch
def test_bark_fine_config():
    """Test BarkFineConfig"""
    config = BarkFineConfig()
    assert config.model_type == "fine_acoustics"
    assert config.n_codes_total == 8
    assert config.n_codes_given == 1


@pytest.mark.pytorch
def test_bark_main_config():
    """Test BarkConfig"""
    config = BarkConfig()
    assert config.semantic_config is not None
    assert config.coarse_acoustics_config is not None
    assert config.fine_acoustics_config is not None


@pytest.mark.pytorch
def test_bark_config_save_load(tmp_path):
    """Test config save/load"""
    config = BarkSemanticConfig(hidden_size=512, num_layers=6)
    save_dir = tmp_path / "bark_config"
    config.save_pretrained(save_dir)

    loaded_config = BarkSemanticConfig.from_pretrained(save_dir)
    assert loaded_config.hidden_size == 512
    assert loaded_config.num_layers == 6


# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return BarkSemanticConfig(
        block_size=512,
        input_vocab_size=100,
        output_vocab_size=100,
        num_layers=2,
        num_heads=4,
        hidden_size=128,
        dropout=0.0,
    )


@pytest.mark.pytorch
def test_bark_model_forward(small_config):
    """Test BarkModel forward pass"""
    model = BarkModel(small_config)
    model.eval()

    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.input_vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.logits.shape == (batch_size, seq_len, small_config.output_vocab_size)


@pytest.mark.pytorch
def test_bark_semantic_model_forward(small_config):
    """Test BarkSemanticModel forward"""
    model = BarkSemanticModel(small_config)
    model.eval()

    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, small_config.input_vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.logits.shape == (batch_size, seq_len, small_config.output_vocab_size)


@pytest.mark.pytorch
def test_bark_coarse_model_forward(small_config):
    """Test BarkCoarseModel forward"""
    config = BarkCoarseConfig(
        block_size=512,
        input_vocab_size=100,
        output_vocab_size=100,
        num_layers=2,
        num_heads=4,
        hidden_size=128,
        dropout=0.0,
    )
    model = BarkCoarseModel(config)
    model.eval()

    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, config.input_vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.logits.shape == (batch_size, seq_len, config.output_vocab_size)


@pytest.mark.pytorch
def test_bark_attention(small_config):
    """Test BarkSelfAttention"""
    attn = BarkSelfAttention(small_config, is_causal=True, layer_idx=0)
    attn.eval()

    batch_size, seq_len = 2, 8
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)

    with torch.no_grad():
        output = attn(hidden_states)

    assert output.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bark_mlp(small_config):
    """Test BarkMLP"""
    mlp = BarkMLP(small_config)
    mlp.eval()

    batch_size, seq_len = 2, 10
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)

    with torch.no_grad():
        output = mlp(hidden_states)

    assert output.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bark_block(small_config):
    """Test BarkBlock"""
    block = BarkBlock(small_config, is_causal=True, layer_idx=0)
    block.eval()

    batch_size, seq_len = 2, 8
    hidden_states = torch.randn(batch_size, seq_len, small_config.hidden_size)

    with torch.no_grad():
        output = block(hidden_states)

    assert output.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.pytorch
def test_bark_generation(small_config):
    """Test basic generation"""
    model = BarkModel(small_config)
    model.eval()

    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, small_config.input_vocab_size, (batch_size, seq_len))

    with torch.no_grad():
        generated = model.generate(input_ids, max_new_tokens=3)

    assert generated.shape == (batch_size, seq_len + 3)
