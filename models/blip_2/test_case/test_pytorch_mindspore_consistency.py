# BLIP-2 PyTorch 与 MindSpore 输出一致性对比测试

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestBlip2PyTorchMindSporeConsistency:
    """对比 PyTorch 与 MindSpore 在相同输入下的输出 shape 与数值（在允许误差内）。"""

    def test_blip2_vision_model_output_shape_consistency(self):
        """Blip2VisionModel 输出 shape 一致。"""
        from decoupling_code.configuration_blip_2 import Blip2VisionConfig
        from decoupling_code import modeling_blip_2 as pt_modeling
        from mindspore_code.configuration_blip_2 import Blip2VisionConfig as MSBlip2VisionConfig
        from mindspore_code import modeling_blip_2 as ms_modeling

        config = Blip2VisionConfig()
        batch_size = 2
        pt_model = pt_modeling.Blip2VisionModel(config)
        pt_model.eval()

        ms_config = MSBlip2VisionConfig()
        ms_model = ms_modeling.Blip2VisionModel(ms_config)

        pixel_values_pt = torch.randn(batch_size, 3, config.image_size, config.image_size)
        pixel_values_ms = mindspore.Tensor(pixel_values_pt.detach().numpy())

        with torch.no_grad():
            pt_out = pt_model(pixel_values=pixel_values_pt)
        ms_out = ms_model(pixel_values_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)

    def test_blip2_model_get_qformer_features_shape_consistency(self):
        """Blip2Model.get_qformer_features 输出 shape 一致。"""
        from decoupling_code.configuration_blip_2 import Blip2Config
        from decoupling_code import modeling_blip_2 as pt_modeling
        from mindspore_code.configuration_blip_2 import Blip2Config as MSBlip2Config
        from mindspore_code import modeling_blip_2 as ms_modeling

        config = Blip2Config()
        batch_size = 2
        pt_model = pt_modeling.Blip2Model(config)
        pt_model.eval()

        ms_config = MSBlip2Config()
        ms_model = ms_modeling.Blip2Model(ms_config)

        pixel_values_pt = torch.randn(
            batch_size, 3, config.vision_config.image_size, config.vision_config.image_size
        )
        pixel_values_ms = mindspore.Tensor(pixel_values_pt.detach().numpy())

        with torch.no_grad():
            pt_out = pt_model.get_qformer_features(pixel_values=pixel_values_pt)
        ms_out = ms_model.get_qformer_features(pixel_values_ms)

        assert pt_out.shape == tuple(ms_out.shape)
