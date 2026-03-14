# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# ALIGN MindSpore modeling tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_align import AlignConfig, AlignTextConfig, AlignVisionConfig
from mindspore_code import modeling_align


class TestAlignModelingMS:
    def test_import_modeling_align(self):
        assert hasattr(modeling_align, "AlignTextModel")
        assert hasattr(modeling_align, "AlignVisionModel")
        assert hasattr(modeling_align, "AlignModel")

    def test_align_text_model_construct_output_shape(self):
        config = AlignTextConfig()
        model = modeling_align.AlignTextModel(config)
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
        out = model(input_ids=input_ids)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert out.pooler_output.shape == (batch_size, config.hidden_size)

    def test_align_vision_model_construct_output_shape(self):
        config = AlignVisionConfig(image_size=96)
        model = modeling_align.AlignVisionModel(config)
        batch_size = 2
        pixel_values = mint.randn(batch_size, 3, config.image_size, config.image_size)
        out = model(pixel_values=pixel_values)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.pooler_output.shape[0] == batch_size

    def test_align_model_construct_output_shape(self):
        config = AlignConfig()
        config.vision_config.image_size = 96
        model = modeling_align.AlignModel(config)
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.text_config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
        pixel_values = mint.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size)
        out = model(input_ids=input_ids, pixel_values=pixel_values)
        assert hasattr(out, "logits_per_image")
        assert hasattr(out, "logits_per_text")
        assert out.logits_per_image.shape == (batch_size, batch_size)
        assert out.logits_per_text.shape == (batch_size, batch_size)
