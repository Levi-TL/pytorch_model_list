# BEiT PyTorch vs MindSpore consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestBeitPyTorchMindSporeConsistency:
    def test_beit_model_output_shape_consistency(self):
        from decoupling_code.configuration_beit import BeitConfig
        from decoupling_code import modeling_beit as pt_modeling
        from mindspore_code.configuration_beit import BeitConfig as MSBeitConfig
        from mindspore_code import modeling_beit as ms_modeling

        config = BeitConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=64,
            patch_size=16,
            num_labels=10,
        )
        batch_size = 2

        pt_model = pt_modeling.BeitModel(config)
        pt_model.eval()

        ms_config = MSBeitConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=64,
            patch_size=16,
            num_labels=10,
        )
        ms_model = ms_modeling.BeitModel(ms_config)

        import numpy as np
        pixel_values_np = np.random.randn(batch_size, 3, config.image_size, config.image_size).astype("float32")

        pixel_values_pt = torch.from_numpy(pixel_values_np)
        pixel_values_ms = mindspore.Tensor(pixel_values_np)

        with torch.no_grad():
            pt_out = pt_model(pixel_values=pixel_values_pt)
        ms_out = ms_model(pixel_values=pixel_values_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)

    def test_beit_for_image_classification_output_shape_consistency(self):
        from decoupling_code.configuration_beit import BeitConfig
        from decoupling_code import modeling_beit as pt_modeling
        from mindspore_code.configuration_beit import BeitConfig as MSBeitConfig
        from mindspore_code import modeling_beit as ms_modeling

        config = BeitConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=64,
            patch_size=16,
            num_labels=10,
        )
        batch_size = 2

        pt_model = pt_modeling.BeitForImageClassification(config)
        pt_model.eval()

        ms_config = MSBeitConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=128,
            image_size=64,
            patch_size=16,
            num_labels=10,
        )
        ms_model = ms_modeling.BeitForImageClassification(ms_config)

        import numpy as np
        pixel_values_np = np.random.randn(batch_size, 3, config.image_size, config.image_size).astype("float32")

        pixel_values_pt = torch.from_numpy(pixel_values_np)
        pixel_values_ms = mindspore.Tensor(pixel_values_np)

        with torch.no_grad():
            pt_out = pt_model(pixel_values=pixel_values_pt)
        ms_out = ms_model(pixel_values=pixel_values_ms)

        assert pt_out.logits.shape == tuple(ms_out.logits.shape)
