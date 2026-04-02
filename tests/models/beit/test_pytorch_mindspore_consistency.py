# BEiT PyTorch-MindSpore consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

import numpy as np
import torch
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_beit import BeitConfig as PTConfig
from mindspore_code.configuration_beit import BeitConfig as MSConfig
from decoupling_code import modeling_beit as pt_modeling
from mindspore_code import modeling_beit as ms_modeling


RANDOM_SEED = 42
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_mindspore_seed(seed=RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.

    This ensures both models have identical initial weights.
    """
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()

    # Get MindSpore parameters
    ms_params = {}
    for param in ms_model.get_parameters(expand=True):
        ms_params[param.name] = param

    # Copy weights
    for pt_name, pt_tensor in pt_state_dict.items():
        # MindSpore uses the same '.' separator as PyTorch
        ms_name = pt_name

        if ms_name in ms_params:
            # Convert PyTorch tensor to numpy, then to MindSpore Parameter
            pt_numpy = pt_tensor.detach().numpy()
            ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
        else:
            print(f"Warning: {ms_name} not found in MindSpore model")


def assert_allclose(pt_tensor, ms_tensor, rtol=RTOL, atol=ATOL, msg=""):
    """Compare PyTorch and MindSpore tensors numerically."""
    pt_np = pt_tensor.detach().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor

    assert pt_np.shape == ms_np.shape, f"Shape mismatch: {pt_np.shape} vs {ms_np.shape}"

    allclose = np.allclose(pt_np, ms_np, rtol=rtol, atol=atol)
    if not allclose:
        max_diff = np.max(np.abs(pt_np - ms_np))
        mean_diff = np.mean(np.abs(pt_np - ms_np))
        print(f"Max diff: {max_diff}, Mean diff: {mean_diff}")

    assert allclose, f"Values differ (rtol={rtol}, atol={atol}): {msg}"


class TestBeitModelConsistency:
    """Consistency tests for BeitModel."""

    def test_beit_model_output_consistency(self):
        """Verify BeitModel outputs match between PyTorch and MindSpore."""
        pt_config = PTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            image_size=224,
            patch_size=16,
            num_channels=3,
        )
        ms_config = MSConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            image_size=224,
            patch_size=16,
            num_channels=3,
        )

        # Create models
        set_torch_seed()
        pt_model = pt_modeling.BeitModel(pt_config)
        pt_model.eval()

        ms_model = ms_modeling.BeitModel(ms_config)

        # Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Create same input
        batch_size = 2
        torch.manual_seed(123)
        pt_pixel_values = torch.randn(batch_size, pt_config.num_channels, pt_config.image_size, pt_config.image_size)
        ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(pixel_values=pt_pixel_values)
        ms_out = ms_model(pixel_values=ms_pixel_values)

        # Compare outputs
        assert_allclose(pt_out.last_hidden_state, ms_out.last_hidden_state, msg="BeitModel last_hidden_state")


class TestBeitForImageClassificationConsistency:
    """Consistency tests for BeitForImageClassification."""

    def test_beit_for_image_classification_output_consistency(self):
        """Verify BeitForImageClassification outputs match between PyTorch and MindSpore."""
        pt_config = PTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            image_size=224,
            patch_size=16,
            num_channels=3,
            num_labels=10,
        )
        ms_config = MSConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            image_size=224,
            patch_size=16,
            num_channels=3,
            num_labels=10,
        )

        # Create models
        set_torch_seed()
        pt_model = pt_modeling.BeitForImageClassification(pt_config)
        pt_model.eval()

        ms_model = ms_modeling.BeitForImageClassification(ms_config)

        # Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Create same input
        batch_size = 2
        torch.manual_seed(123)
        pt_pixel_values = torch.randn(batch_size, pt_config.num_channels, pt_config.image_size, pt_config.image_size)
        ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(pixel_values=pt_pixel_values)
        ms_out = ms_model(pixel_values=ms_pixel_values)

        # Compare outputs
        assert_allclose(pt_out.logits, ms_out.logits, msg="BeitForImageClassification logits")
