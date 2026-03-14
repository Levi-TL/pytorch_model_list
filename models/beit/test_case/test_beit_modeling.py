# BEiT decoupling modeling import and forward output shape tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_beit import BeitConfig
from decoupling_code import modeling_beit


class TestBeitModelingImport:
    def test_import_modeling(self):
        assert hasattr(modeling_beit, "BeitModel")
        assert hasattr(modeling_beit, "BeitForImageClassification")
        assert hasattr(modeling_beit, "BeitPreTrainedModel")

    def test_beit_model_forward_output_shape(self):
        config = BeitConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=64,
            patch_size=16,
            num_labels=10,
        )
        model = modeling_beit.BeitModel(config)
        model.eval()
        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, config.image_size, config.image_size)
        with torch.no_grad():
            out = model(pixel_values=pixel_values)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape[0] == batch_size
        assert out.pooler_output.shape == (batch_size, config.hidden_size)

    def test_beit_for_image_classification_forward_output_shape(self):
        config = BeitConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=64,
            patch_size=16,
            num_labels=10,
        )
        model = modeling_beit.BeitForImageClassification(config)
        model.eval()
        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, config.image_size, config.image_size)
        with torch.no_grad():
            out = model(pixel_values=pixel_values)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, config.num_labels)
