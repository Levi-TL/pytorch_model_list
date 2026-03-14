# Aimv2 PyTorch vs MindSpore consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _small_config():
    from decoupling_code.configuration_aimv2 import (
        Aimv2Config,
        Aimv2VisionConfig,
        Aimv2TextConfig,
    )

    vc = Aimv2VisionConfig(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
        patch_size=14,
        image_size=56,
    )
    tc = Aimv2TextConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
    )
    return Aimv2Config(vision_config=vc, text_config=tc, projection_dim=32)


class TestAimv2PyTorchMindSporeConsistency:
    def test_aimv2_vision_model_output_shape_consistency(self):
        from decoupling_code.configuration_aimv2 import Aimv2VisionConfig
        from decoupling_code import modeling_aimv2 as pt_modeling
        from mindspore_code.configuration_aimv2 import Aimv2VisionConfig as MSVisionConfig
        from mindspore_code import modeling_aimv2 as ms_modeling

        config = Aimv2VisionConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=128,
            patch_size=14,
            image_size=56,
        )
        batch_size = 2
        pt_model = pt_modeling.Aimv2VisionModel(config)
        pt_model.eval()

        ms_config = MSVisionConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=128,
            patch_size=14,
            image_size=56,
        )
        ms_model = ms_modeling.Aimv2VisionModel(ms_config)

        pixel_values_pt = torch.randn(batch_size, 3, config.image_size, config.image_size)
        pixel_values_ms = mindspore.Tensor(pixel_values_pt.detach().numpy())

        with torch.no_grad():
            pt_out = pt_model(pixel_values=pixel_values_pt)
        ms_out = ms_model(pixel_values=pixel_values_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)

    def test_aimv2_model_output_shape_consistency(self):
        from decoupling_code import modeling_aimv2 as pt_modeling
        from mindspore_code import modeling_aimv2 as ms_modeling

        config = _small_config()
        batch_size = 2
        pt_model = pt_modeling.Aimv2Model(config)
        pt_model.eval()
        ms_model = ms_modeling.Aimv2Model(config)

        pixel_values_pt = torch.randn(
            batch_size, 3, config.vision_config.image_size, config.vision_config.image_size
        )
        input_ids_pt = torch.randint(0, config.text_config.vocab_size, (batch_size, 8))

        pixel_values_ms = mindspore.Tensor(pixel_values_pt.detach().numpy())
        input_ids_ms = mindspore.Tensor(input_ids_pt.detach().numpy().astype("int32"))

        with torch.no_grad():
            pt_out = pt_model(pixel_values=pixel_values_pt, input_ids=input_ids_pt)
        ms_out = ms_model(pixel_values=pixel_values_ms, input_ids=input_ids_ms)

        assert pt_out.logits_per_image.shape == tuple(ms_out.logits_per_image.shape)
        assert pt_out.logits_per_text.shape == tuple(ms_out.logits_per_text.shape)
