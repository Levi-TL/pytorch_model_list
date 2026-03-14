# ALIGN PyTorch vs MindSpore output shape consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")
mint = mindspore.mint

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestAlignPyTorchMindSporeConsistency:
    def test_align_text_model_output_shape_consistency(self):
        from decoupling_code.configuration_align import AlignTextConfig
        from decoupling_code import modeling_align as pt_modeling
        from mindspore_code.configuration_align import AlignTextConfig as MSAlignTextConfig
        from mindspore_code import modeling_align as ms_modeling

        config = AlignTextConfig()
        pt_model = pt_modeling.AlignTextModel(config)
        pt_model.eval()

        ms_config = MSAlignTextConfig()
        ms_model = ms_modeling.AlignTextModel(ms_config)

        batch_size, seq_len = 2, 16
        input_ids_pt = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        input_ids_ms = mindspore.Tensor(input_ids_pt.numpy(), dtype=mindspore.int32)

        with torch.no_grad():
            pt_out = pt_model(input_ids=input_ids_pt)
        ms_out = ms_model(input_ids=input_ids_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)

    def test_align_vision_model_output_shape_consistency(self):
        from decoupling_code.configuration_align import AlignVisionConfig
        from decoupling_code import modeling_align as pt_modeling
        from mindspore_code.configuration_align import AlignVisionConfig as MSAlignVisionConfig
        from mindspore_code import modeling_align as ms_modeling

        config = AlignVisionConfig(image_size=96)
        pt_model = pt_modeling.AlignVisionModel(config)
        pt_model.eval()

        ms_config = MSAlignVisionConfig(image_size=96)
        ms_model = ms_modeling.AlignVisionModel(ms_config)

        batch_size = 2
        pixel_values_pt = torch.randn(batch_size, 3, config.image_size, config.image_size)
        pixel_values_ms = mindspore.Tensor(pixel_values_pt.numpy())

        with torch.no_grad():
            pt_out = pt_model(pixel_values=pixel_values_pt)
        ms_out = ms_model(pixel_values=pixel_values_ms)

        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)
        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)

    def test_align_model_output_shape_consistency(self):
        from decoupling_code.configuration_align import AlignConfig
        from decoupling_code import modeling_align as pt_modeling
        from mindspore_code.configuration_align import AlignConfig as MSAlignConfig
        from mindspore_code import modeling_align as ms_modeling

        config = AlignConfig()
        config.vision_config.image_size = 96
        pt_model = pt_modeling.AlignModel(config)
        pt_model.eval()

        ms_config = MSAlignConfig()
        ms_config.vision_config.image_size = 96
        ms_model = ms_modeling.AlignModel(ms_config)

        batch_size, seq_len = 2, 16
        input_ids_pt = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_len))
        pixel_values_pt = torch.randn(batch_size, 3, 96, 96)

        input_ids_ms = mindspore.Tensor(input_ids_pt.numpy(), dtype=mindspore.int32)
        pixel_values_ms = mindspore.Tensor(pixel_values_pt.numpy())

        with torch.no_grad():
            pt_out = pt_model(input_ids=input_ids_pt, pixel_values=pixel_values_pt)
        ms_out = ms_model(input_ids=input_ids_ms, pixel_values=pixel_values_ms)

        assert pt_out.logits_per_image.shape == tuple(ms_out.logits_per_image.shape)
        assert pt_out.logits_per_text.shape == tuple(ms_out.logits_per_text.shape)
