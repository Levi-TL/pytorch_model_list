# AltCLIP PyTorch vs MindSpore consistency tests

import sys
import os
import pytest
import numpy as np

pytestmark = pytest.mark.consistency

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from mindspore import Tensor, context
context.set_context(mode=context.PYNATIVE_MODE)
import mindspore

from decoupling_code.configuration_altclip import (
    AltCLIPConfig as PTAltCLIPConfig,
    AltCLIPTextConfig as PTAltCLIPTextConfig,
    AltCLIPVisionConfig as PTAltCLIPVisionConfig,
)
from decoupling_code import modeling_altclip as pt_modeling
from mindspore_code.configuration_altclip import (
    AltCLIPConfig as MSAltCLIPConfig,
    AltCLIPTextConfig as MSAltCLIPTextConfig,
    AltCLIPVisionConfig as MSAltCLIPVisionConfig,
)
from mindspore_code import modeling_altclip as ms_modeling


def _small_config():
    tc = {
        "vocab_size": 100,
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 64,
        "max_position_embeddings": 64,
        "project_dim": 24,
    }
    vc = {
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "intermediate_size": 64,
        "patch_size": 8,
        "image_size": 32,
    }
    pt_config = PTAltCLIPConfig(
        vision_config=PTAltCLIPVisionConfig(**vc),
        text_config=PTAltCLIPTextConfig(**tc),
        projection_dim=24,
    )
    ms_config = MSAltCLIPConfig(
        vision_config=MSAltCLIPVisionConfig(**vc),
        text_config=MSAltCLIPTextConfig(**tc),
        projection_dim=24,
    )
    return pt_config, ms_config


class TestAltCLIPConsistency:
    def test_vision_output_shape_consistency(self):
        pt_config, ms_config = _small_config()
        pt_model = pt_modeling.AltCLIPVisionModel(pt_config.vision_config)
        ms_model = ms_modeling.AltCLIPVisionModel(ms_config.vision_config)
        pt_model.eval()
        batch_size = 2
        vc = pt_config.vision_config
        np_img = np.random.randn(batch_size, 3, vc.image_size, vc.image_size).astype(np.float32)

        with torch.no_grad():
            pt_out = pt_model(pixel_values=torch.from_numpy(np_img))

        ms_out = ms_model(pixel_values=Tensor(np_img))

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)

    def test_text_output_shape_consistency(self):
        pt_config, ms_config = _small_config()
        pt_model = pt_modeling.AltCLIPTextModel(pt_config.text_config)
        ms_model = ms_modeling.AltCLIPTextModel(ms_config.text_config)
        pt_model.eval()
        batch_size, seq_len = 2, 8
        tc = pt_config.text_config
        np_ids = np.random.randint(0, tc.vocab_size, (batch_size, seq_len)).astype(np.int64)

        with torch.no_grad():
            pt_out = pt_model(input_ids=torch.from_numpy(np_ids))

        ms_out = ms_model(input_ids=Tensor(np_ids.astype(np.int32)))

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)

    def test_full_model_output_shape_consistency(self):
        pt_config, ms_config = _small_config()
        pt_model = pt_modeling.AltCLIPModel(pt_config)
        ms_model = ms_modeling.AltCLIPModel(ms_config)
        pt_model.eval()
        batch_size = 2
        vc, tc = pt_config.vision_config, pt_config.text_config
        np_img = np.random.randn(batch_size, 3, vc.image_size, vc.image_size).astype(np.float32)
        np_ids = np.random.randint(0, tc.vocab_size, (batch_size, 8)).astype(np.int64)

        with torch.no_grad():
            pt_out = pt_model(pixel_values=torch.from_numpy(np_img), input_ids=torch.from_numpy(np_ids))

        ms_out = ms_model(
            pixel_values=Tensor(np_img),
            input_ids=Tensor(np_ids.astype(np.int32)),
            return_dict=True,
        )

        assert pt_out.logits_per_image.shape == tuple(ms_out.logits_per_image.shape)
        assert pt_out.logits_per_text.shape == tuple(ms_out.logits_per_text.shape)
