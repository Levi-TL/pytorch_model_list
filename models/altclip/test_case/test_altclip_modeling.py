# AltCLIP decoupling modeling import and forward output shape tests

import sys
import os
import pytest
import torch

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_altclip import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig
from decoupling_code import modeling_altclip


def _small_config():
    tc = AltCLIPTextConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
        project_dim=32,
    )
    vc = AltCLIPVisionConfig(
        hidden_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=128,
        patch_size=16,
        image_size=64,
    )
    return AltCLIPConfig(vision_config=vc, text_config=tc, projection_dim=32)


class TestAltCLIPModelingImport:
    def test_import_modeling_altclip(self):
        assert hasattr(modeling_altclip, "AltCLIPVisionModel")
        assert hasattr(modeling_altclip, "AltCLIPTextModel")
        assert hasattr(modeling_altclip, "AltCLIPModel")

    def test_altclip_vision_model_forward_output_shape(self):
        config = _small_config()
        vc = config.vision_config
        model = modeling_altclip.AltCLIPVisionModel(vc)
        model.eval()
        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, vc.image_size, vc.image_size)
        with torch.no_grad():
            out = model(pixel_values=pixel_values)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        num_patches = (vc.image_size // vc.patch_size) ** 2
        assert out.last_hidden_state.shape == (batch_size, num_patches + 1, vc.hidden_size)
        assert out.pooler_output.shape == (batch_size, vc.hidden_size)

    def test_altclip_text_model_forward_output_shape(self):
        config = _small_config()
        tc = config.text_config
        model = modeling_altclip.AltCLIPTextModel(tc)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, tc.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape == (batch_size, seq_len, tc.project_dim)
        assert out.pooler_output.shape == (batch_size, tc.project_dim)

    def test_altclip_model_forward_output_shape(self):
        config = _small_config()
        model = modeling_altclip.AltCLIPModel(config)
        model.eval()
        batch_size = 2
        pixel_values = torch.randn(
            batch_size, 3, config.vision_config.image_size, config.vision_config.image_size
        )
        input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, 8))
        with torch.no_grad():
            out = model(pixel_values=pixel_values, input_ids=input_ids)
        assert hasattr(out, "logits_per_image")
        assert hasattr(out, "logits_per_text")
        assert out.logits_per_image.shape == (batch_size, batch_size)
        assert out.logits_per_text.shape == (batch_size, batch_size)
