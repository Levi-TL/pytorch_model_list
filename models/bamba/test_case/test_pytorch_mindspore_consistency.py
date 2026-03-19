"""Bamba PyTorch vs MindSpore consistency tests"""

import sys
import os
import numpy as np

# Add paths
pytorch_path = os.path.join(os.path.dirname(__file__), '..', 'decoupling_code')
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(pytorch_path))

import pytest
import torch

# Save PyTorch path, then switch to MindSpore
_pytorch_path = sys.path[0]
sys.path[0] = os.path.abspath(mindspore_path)

import mindspore
from mindspore import Tensor
from configuration_bamba import BambaConfig as MSConfig
from modeling_bamba import BambaModel as MSModel

# Restore PyTorch path
sys.path[0] = _pytorch_path

from configuration_bamba import BambaConfig as PTConfig
from modeling_bamba import BambaModel as PTModel


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model"""
    pt_params = {}
    for name, param in pt_model.named_parameters():
        pt_params[name] = param.data.numpy()

    for param in ms_model.get_parameters():
        name = param.name
        # Try different naming conventions
        candidates = [
            name,
            name.replace("_", "."),
            name.replace("layers.", "layers_"),
        ]

        for candidate in candidates:
            if candidate in pt_params:
                param.set_data(Tensor(pt_params[candidate]))
                break


@pytest.fixture
def small_config():
    return {
        "vocab_size": 100,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 128,
        "max_position_embeddings": 512,
    }


@pytest.mark.consistency
def test_config_consistency(small_config):
    """Test config consistency"""
    pt_config = PTConfig(**small_config)
    ms_config = MSConfig(**small_config)

    assert pt_config.vocab_size == ms_config.vocab_size
    assert pt_config.hidden_size == ms_config.hidden_size
    assert pt_config.num_hidden_layers == ms_config.num_hidden_layers


@pytest.mark.consistency
def test_model_output_consistency(small_config):
    """Test model output consistency with fixed seed"""
    # Set seeds
    torch.manual_seed(42)
    mindspore.set_seed(42)

    # Create configs
    pt_config = PTConfig(**small_config)
    ms_config = MSConfig(**small_config)

    # Create models
    pt_model = PTModel(pt_config)
    ms_model = MSModel(ms_config)

    # Copy weights
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

    # Set eval mode
    pt_model.eval()
    ms_model.set_train(False)

    # Create inputs
    batch_size, seq_len = 1, 4
    pt_input = torch.randint(0, small_config["vocab_size"], (batch_size, seq_len))
    ms_input = Tensor(pt_input.numpy(), dtype=mindspore.int32)

    # Forward
    with torch.no_grad():
        pt_output = pt_model(pt_input)

    ms_output = ms_model(ms_input)

    # Compare
    pt_hidden = pt_output.last_hidden_state.numpy()
    ms_hidden = ms_output.last_hidden_state.asnumpy()

    # Allow for small numerical differences
    max_diff = np.max(np.abs(pt_hidden - ms_hidden))
    mean_diff = np.mean(np.abs(pt_hidden - ms_hidden))

    print(f"Max diff: {max_diff}")
    print(f"Mean diff: {mean_diff}")

    # Assert outputs are close (allowing for some numerical differences)
    assert max_diff < 1.0, f"Max difference too large: {max_diff}"
    assert mean_diff < 0.1, f"Mean difference too large: {mean_diff}"
