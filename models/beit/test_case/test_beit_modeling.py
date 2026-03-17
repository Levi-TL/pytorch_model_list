# BEiT PyTorch modeling tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_beit import BeitConfig
from decoupling_code import modeling_beit


RANDOM_SEED = 42


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TestBeitModelingImport:
    """Test that all main classes can be imported."""

    def test_import_beit_model(self):
        """Test BeitModel can be imported."""
        assert hasattr(modeling_beit, "BeitModel")

    def test_import_beit_for_image_classification(self):
        """Test BeitForImageClassification can be imported."""
        assert hasattr(modeling_beit, "BeitForImageClassification")


class TestBeitModel:
    """Test BEiT model with fixed seed."""

    def test_beit_model_forward_output(self):
        """Test BeitModel forward pass with deterministic input."""
        set_torch_seed()

        config = BeitConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            image_size=224,
            patch_size=16,
            num_channels=3,
        )
        model = modeling_beit.BeitModel(config)
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, config.num_channels, config.image_size, config.image_size)

        with torch.no_grad():
            out = model(pixel_values=pixel_values)

        # Shape validation: (batch_size, num_patches + 1, hidden_size)
        # num_patches = (image_size / patch_size) ** 2 = (224/16)^2 = 196
        num_patches = (config.image_size // config.patch_size) ** 2
        assert out.last_hidden_state.shape == (batch_size, num_patches + 1, config.hidden_size)

        # Record first few output values
        first_output = out.last_hidden_state[0, 0, :5].numpy()
        print(f"BeitModel - First 5 outputs: {first_output}")


class TestBeitForImageClassification:
    """Test BEiT for image classification with fixed seed."""

    def test_beit_for_image_classification_forward_output(self):
        """Test BeitForImageClassification forward pass with deterministic input."""
        set_torch_seed()

        config = BeitConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            image_size=224,
            patch_size=16,
            num_channels=3,
            num_labels=10,
        )
        model = modeling_beit.BeitForImageClassification(config)
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, config.num_channels, config.image_size, config.image_size)

        with torch.no_grad():
            out = model(pixel_values=pixel_values)

        # Shape validation: (batch_size, num_labels)
        assert out.logits.shape == (batch_size, config.num_labels)

        # Record first few output values
        first_output = out.logits[0, :5].numpy()
        print(f"BeitForImageClassification - First 5 logits: {first_output}")
