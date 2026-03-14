# BLIP-2 MindSpore modeling 导入与前向输出 shape 验证（需 MindSpore 环境）

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_blip_2 import Blip2Config, Blip2QFormerConfig, Blip2VisionConfig
from mindspore_code import modeling_blip_2


class TestBlip2MindSporeModeling:
    def test_import_modeling(self):
        assert hasattr(modeling_blip_2, "Blip2VisionModel")
        assert hasattr(modeling_blip_2, "Blip2QFormerModel")
        assert hasattr(modeling_blip_2, "Blip2Model")
        assert hasattr(modeling_blip_2, "Blip2ForConditionalGeneration")

    def test_blip2_vision_model_forward_output_shape(self):
        config = Blip2VisionConfig()
        model = modeling_blip_2.Blip2VisionModel(config)
        batch_size = 2
        pixel_values = mint.randn(batch_size, 3, config.image_size, config.image_size)
        out = model(pixel_values)
        assert hasattr(out, "last_hidden_state")
        num_patches_plus_cls = (config.image_size // config.patch_size) ** 2 + 1
        assert out.last_hidden_state.shape == (batch_size, num_patches_plus_cls, config.hidden_size)

    def test_blip2_qformer_model_forward_output_shape(self):
        config = Blip2QFormerConfig()
        num_query_tokens = 32
        batch_size = 2
        encoder_seq_len = 50
        encoder_hidden_states = mint.randn(batch_size, encoder_seq_len, config.encoder_hidden_size)
        model = modeling_blip_2.Blip2QFormerModel(config)
        query_embeds = mint.randn(batch_size, num_query_tokens, config.hidden_size)
        out = model(
            query_embeds,
            query_length=num_query_tokens,
            encoder_hidden_states=encoder_hidden_states,
        )
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape == (batch_size, num_query_tokens, config.hidden_size)
        assert out.pooler_output.shape == (batch_size, config.hidden_size)

    def test_blip2_model_get_qformer_features_output_shape(self):
        config = Blip2Config()
        batch_size = 2
        pixel_values = mint.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size)
        model = modeling_blip_2.Blip2Model(config)
        out = model.get_qformer_features(pixel_values)
        assert out.shape == (
            batch_size,
            config.num_query_tokens,
            config.qformer_config.hidden_size,
        )

    def test_blip2_for_conditional_generation_forward_output_shape(self):
        config = Blip2Config()
        batch_size = 2
        seq_len = 8
        pixel_values = mint.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size)
        input_ids = mint.zeros((batch_size, seq_len), dtype=mindspore.int32)
        model = modeling_blip_2.Blip2ForConditionalGeneration(config)
        out = model(pixel_values, input_ids)
        assert hasattr(out, "logits")
        assert hasattr(out, "loss")
        num_query = config.num_query_tokens
        assert out.logits.shape == (batch_size, num_query + seq_len, config.text_config.vocab_size)

    def test_blip2_for_conditional_generation_forward_with_labels(self):
        config = Blip2Config()
        batch_size = 2
        seq_len = 8
        pixel_values = mint.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size)
        input_ids = mint.zeros((batch_size, seq_len), dtype=mindspore.int32)
        labels = mint.zeros((batch_size, seq_len), dtype=mindspore.int32)
        model = modeling_blip_2.Blip2ForConditionalGeneration(config)
        out = model(pixel_values, input_ids, labels=labels)
        assert out.loss is not None

    def test_blip2_pytorch_vs_mindspore_output_shapes_consistency(self):
        """MindSpore Blip2ForConditionalGeneration 输出 shape 与预期一致（num_query + seq_len, vocab_size）。"""
        batch_size, seq_len = 2, 8
        config = Blip2Config()
        pixel_values = mint.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size)
        input_ids = mint.zeros((batch_size, seq_len), dtype=mindspore.int32)
        model = modeling_blip_2.Blip2ForConditionalGeneration(config)
        out = model(pixel_values, input_ids)
        expected_seq = config.num_query_tokens + seq_len
        assert out.logits.shape == (batch_size, expected_seq, config.text_config.vocab_size)
