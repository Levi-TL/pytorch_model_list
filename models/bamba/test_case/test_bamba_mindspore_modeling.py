"""Bamba MindSpore modeling tests (includes config tests)"""

import sys
import os

# Add mindspore_code to path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(mindspore_path))

import pytest
import mindspore
from mindspore import Tensor
from configuration_bamba import BambaConfig
from modeling_bamba import BambaModel, BambaForCausalLM, BambaAttention, BambaMLP


# ========== Config Tests (merged into modeling file per skill spec) ==========

@pytest.mark.mindspore
def test_bamba_mindspore_config_default():
    """Test MindSpore config default values"""
    config = BambaConfig()
    assert config.vocab_size == 128000
    assert config.hidden_size == 4096
    assert config.num_hidden_layers == 32


@pytest.mark.mindspore
def test_bamba_mindspore_config_creation():
    """Test MindSpore config creation with custom values"""
    config = BambaConfig(
        vocab_size=1000,
        hidden_size=256,
        num_hidden_layers=2,
    )
    assert config.vocab_size == 1000
    assert config.hidden_size == 256
    assert config.num_hidden_layers == 2


@pytest.mark.mindspore
def test_bamba_mindspore_config_mamba_params():
    """Test MindSpore mamba specific parameters"""
    config = BambaConfig()
    assert config.mamba_n_heads == 128
    assert config.mamba_d_state == 256


# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    return BambaConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=128,
        max_position_embeddings=512,
    )


@pytest.mark.mindspore
def test_mindspore_model_forward(small_config):
    """Test MindSpore model forward"""
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    model = BambaModel(small_config)
    model.set_train(False)

    batch_size, seq_len = 1, 4
    input_ids = Tensor([[1, 2, 3, 4]], dtype=mindspore.int32)

    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)


@pytest.mark.mindspore
def test_mindspore_causal_lm(small_config):
    """Test MindSpore Causal LM"""
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    model = BambaForCausalLM(small_config)
    model.set_train(False)

    input_ids = Tensor([[1, 2, 3]], dtype=mindspore.int32)

    outputs = model(input_ids)
    assert outputs.logits.shape[0] == 1
    assert outputs.logits.shape[1] == 3
    assert outputs.logits.shape[2] == small_config.vocab_size


@pytest.mark.mindspore
def test_mindspore_mlp(small_config):
    """Test MindSpore MLP"""
    mlp = BambaMLP(small_config)
    mlp.set_train(False)

    batch_size, seq_len = 1, 4
    hidden_states = Tensor([[0.1] * small_config.hidden_size] * seq_len, dtype=mindspore.float32).expand_dims(0)

    output = mlp(hidden_states)
    assert output.shape == (batch_size, seq_len, small_config.hidden_size)
