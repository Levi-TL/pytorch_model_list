# AltCLIP decoupling config tests

import sys
import os
import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_altclip import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig


class TestAltCLIPTextConfig:
    def test_default_initialization(self):
        config = AltCLIPTextConfig()
        assert config.vocab_size == 250002
        assert config.hidden_size == 1024
        assert config.num_hidden_layers == 24
        assert config.num_attention_heads == 16
        assert config.project_dim == 768
        assert config.chunk_size_feed_forward == 0

    def test_custom_initialization(self):
        config = AltCLIPTextConfig(hidden_size=512, num_hidden_layers=6)
        assert config.hidden_size == 512
        assert config.num_hidden_layers == 6


class TestAltCLIPVisionConfig:
    def test_default_initialization(self):
        config = AltCLIPVisionConfig()
        assert config.hidden_size == 768
        assert config.num_attention_heads == 12
        assert config.patch_size == 32
        assert config.image_size == 224
        assert config.hidden_act == "quick_gelu"

    def test_custom_initialization(self):
        config = AltCLIPVisionConfig(hidden_size=512, image_size=384)
        assert config.hidden_size == 512
        assert config.image_size == 384


class TestAltCLIPConfig:
    def test_default_initialization(self):
        config = AltCLIPConfig()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.projection_dim == 768
        assert config.logit_scale_init_value == 2.6592

    def test_custom_sub_configs(self):
        config = AltCLIPConfig(
            vision_config={"hidden_size": 512},
            text_config={"hidden_size": 768},
        )
        assert config.vision_config.hidden_size == 512
        assert config.text_config.hidden_size == 768
