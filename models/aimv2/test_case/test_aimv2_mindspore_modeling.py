# Aimv2 MindSpore modeling import and construct output shape tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aimv2 import Aimv2Config, Aimv2VisionConfig, Aimv2TextConfig
from mindspore_code import modeling_aimv2


def _small_config():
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


class TestAimv2MindSporeModeling:
    def test_import_modeling(self):
        assert hasattr(modeling_aimv2, "Aimv2VisionModel")
        assert hasattr(modeling_aimv2, "Aimv2TextModel")
        assert hasattr(modeling_aimv2, "Aimv2Model")

    def test_aimv2_vision_model_construct_output_shape(self):
        config = _small_config()
        vc = config.vision_config
        model = modeling_aimv2.Aimv2VisionModel(vc)
        batch_size = 2
        pixel_values = mint.randn(batch_size, 3, vc.image_size, vc.image_size)
        out = model(pixel_values=pixel_values)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        num_patches = (vc.image_size // vc.patch_size) ** 2
        assert out.last_hidden_state.shape == (batch_size, num_patches, vc.hidden_size)
        assert out.pooler_output.shape == (batch_size, vc.hidden_size)

    def test_aimv2_text_model_construct_output_shape(self):
        config = _small_config()
        tc = config.text_config
        model = modeling_aimv2.Aimv2TextModel(tc)
        batch_size, seq_len = 2, 8
        input_ids = mint.randint(0, tc.vocab_size, (batch_size, seq_len))
        out = model(input_ids=input_ids)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape == (batch_size, seq_len, tc.hidden_size)
        assert out.pooler_output.shape == (batch_size, tc.hidden_size)

    def test_aimv2_model_construct_output_shape(self):
        config = _small_config()
        model = modeling_aimv2.Aimv2Model(config)
        batch_size = 2
        pixel_values = mint.randn(
            batch_size, 3, config.vision_config.image_size, config.vision_config.image_size
        )
        input_ids = mint.randint(0, config.text_config.vocab_size, (batch_size, 8))
        out = model(pixel_values=pixel_values, input_ids=input_ids)
        assert hasattr(out, "logits_per_image")
        assert hasattr(out, "logits_per_text")
        assert out.logits_per_image.shape == (batch_size, batch_size)
        assert out.logits_per_text.shape == (batch_size, batch_size)
