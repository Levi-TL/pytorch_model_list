"""Bamba MindSpore configuration tests"""

import sys
import os

# Add mindspore_code to path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(mindspore_path))

import pytest
from configuration_bamba import BambaConfig


@pytest.mark.mindspore
def test_mindspore_config_creation():
    """Test MindSpore config creation"""
    config = BambaConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
    )
    assert config.vocab_size == 1000
    assert config.hidden_size == 256
    assert config.num_hidden_layers == 2


@pytest.mark.mindspore
def test_mindspore_config_defaults():
    """Test MindSpore config defaults"""
    config = BambaConfig()
    assert config.vocab_size == 128000
    assert config.hidden_size == 4096
    assert config.num_attention_heads == 32


@pytest.mark.mindspore
def test_mindspore_config_mamba_params():
    """Test MindSpore mamba params"""
    config = BambaConfig()
    assert config.mamba_n_heads == 128
    assert config.mamba_d_state == 256
