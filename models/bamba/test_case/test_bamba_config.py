"""Bamba configuration tests"""

import sys
import os

# Add decoupling_code to path
decoupling_path = os.path.join(os.path.dirname(__file__), '..', 'decoupling_code')
sys.path.insert(0, os.path.abspath(decoupling_path))

import pytest
from configuration_bamba import BambaConfig


@pytest.mark.pytorch
def test_bamba_config_default():
    """Test default config creation"""
    config = BambaConfig()
    assert config.vocab_size == 128000
    assert config.hidden_size == 4096
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 32
    assert config.num_key_value_heads == 8


@pytest.mark.pytorch
def test_bamba_config_custom():
    """Test custom config values"""
    config = BambaConfig(
        vocab_size=1000,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=8,
    )
    assert config.vocab_size == 1000
    assert config.hidden_size == 512
    assert config.num_hidden_layers == 4
    assert config.num_attention_heads == 8


@pytest.mark.pytorch
def test_bamba_config_save_load(tmp_path):
    """Test config save and load"""
    config = BambaConfig(hidden_size=768, num_hidden_layers=6)
    save_dir = tmp_path / "bamba_config"
    config.save_pretrained(save_dir)

    loaded_config = BambaConfig.from_pretrained(save_dir)
    assert loaded_config.hidden_size == 768
    assert loaded_config.num_hidden_layers == 6


@pytest.mark.pytorch
def test_bamba_mamba_params():
    """Test mamba specific parameters"""
    config = BambaConfig()
    assert config.mamba_n_heads == 128
    assert config.mamba_d_state == 256
    assert config.mamba_d_conv == 4
    assert config.mamba_expand == 2


@pytest.mark.pytorch
def test_bamba_layers_block_type():
    """Test layers block type property"""
    # Test without attn_layer_indices (all mamba)
    config = BambaConfig(num_hidden_layers=4)
    assert config.layers_block_type == ["mamba", "mamba", "mamba", "mamba"]

    # Test with specific attention layers
    config = BambaConfig(num_hidden_layers=4, attn_layer_indices=[0, 2])
    assert config.layers_block_type == ["attention", "mamba", "attention", "mamba"]
