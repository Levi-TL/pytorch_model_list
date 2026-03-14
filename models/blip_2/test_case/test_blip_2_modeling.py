# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# BLIP-2 解耦 modeling 导入与前向输出 shape 验证

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_blip_2 import Blip2Config
from decoupling_code import modeling_blip_2


class TestBlip2ModelingImport:
    def test_import_modeling_blip_2(self):
        assert hasattr(modeling_blip_2, "Blip2VisionModel")
        assert hasattr(modeling_blip_2, "Blip2QFormerModel")
        assert hasattr(modeling_blip_2, "Blip2Model")

    def test_blip2_vision_model_forward_output_shape(self):
        config = Blip2Config()
        model = modeling_blip_2.Blip2VisionModel(config.vision_config)
        model.eval()
        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size)
        with torch.no_grad():
            out = model(pixel_values=pixel_values)
        assert hasattr(out, "last_hidden_state")
        num_patches_plus_cls = (config.vision_config.image_size // config.vision_config.patch_size) ** 2 + 1
        assert out.last_hidden_state.shape == (batch_size, num_patches_plus_cls, config.vision_config.hidden_size)

    def test_blip2_qformer_model_forward_output_shape(self):
        """最小配置下 Blip2QFormerModel 前向，校验 last_hidden_state / pooler_output shape。"""
        config = Blip2Config()
        qformer_config = config.qformer_config
        num_query_tokens = 32
        batch_size = 2
        # 偶数层为 cross-attention，需提供 encoder_hidden_states（如 vision 输出）
        encoder_seq_len = 50
        encoder_hidden_states = torch.randn(
            batch_size, encoder_seq_len, qformer_config.encoder_hidden_size
        )
        model = modeling_blip_2.Blip2QFormerModel(qformer_config)
        model.eval()
        query_embeds = torch.randn(batch_size, num_query_tokens, qformer_config.hidden_size)
        with torch.no_grad():
            out = model(
                query_embeds=query_embeds,
                query_length=num_query_tokens,
                encoder_hidden_states=encoder_hidden_states,
            )
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape == (batch_size, num_query_tokens, qformer_config.hidden_size)
        assert out.pooler_output.shape == (batch_size, qformer_config.hidden_size)

    def test_blip2_model_get_qformer_features_output_shape(self):
        """Blip2Model.get_qformer_features(pixel_values) 输出 shape 校验。"""
        config = Blip2Config()
        batch_size = 2
        pixel_values = torch.randn(
            batch_size, 3, config.vision_config.image_size, config.vision_config.image_size
        )
        model = modeling_blip_2.Blip2Model(config)
        model.eval()
        with torch.no_grad():
            out = model.get_qformer_features(pixel_values=pixel_values)
        # 返回 last_hidden_state: (batch, num_query_tokens, qformer_config.hidden_size)
        assert out.shape == (
            batch_size,
            config.num_query_tokens,
            config.qformer_config.hidden_size,
        )
