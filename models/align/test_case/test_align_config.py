# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# ALIGN decoupling configuration tests (PyTorch)

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_align import (
    AlignTextConfig,
    AlignVisionConfig,
    AlignConfig,
)


class TestAlignTextConfig:
    def test_default_initialization(self):
        config = AlignTextConfig()
        assert config.vocab_size == 30522
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 12
        assert config.hidden_act == "gelu"
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_custom_initialization(self):
        config = AlignTextConfig(vocab_size=32000, hidden_size=512, num_hidden_layers=6)
        assert config.vocab_size == 32000
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 6


class TestAlignVisionConfig:
    def test_default_initialization(self):
        config = AlignVisionConfig()
        assert config.num_channels == 3
        assert config.image_size == 600
        assert config.width_coefficient == 2.0
        assert config.depth_coefficient == 3.1
        assert config.hidden_dim == 2560
        assert config.pooling_type == "mean"
        assert config.hidden_act == "swish"

    def test_custom_initialization(self):
        config = AlignVisionConfig(image_size=224, hidden_dim=1280)
        assert config.image_size == 224
        assert config.hidden_dim == 1280


class TestAlignConfig:
    def test_default_initialization(self):
        config = AlignConfig()
        assert hasattr(config, "text_config")
        assert hasattr(config, "vision_config")
        assert config.projection_dim == 640
        assert config.temperature_init_value == 1.0
        assert isinstance(config.text_config, AlignTextConfig)
        assert isinstance(config.vision_config, AlignVisionConfig)

    def test_custom_sub_configs(self):
        config = AlignConfig(
            text_config={"hidden_size": 512},
            vision_config={"image_size": 224},
        )
        assert config.text_config.hidden_size == 512
        assert config.vision_config.image_size == 224
