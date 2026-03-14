# Aimv2 MindSpore config tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aimv2 import Aimv2Config, Aimv2VisionConfig, Aimv2TextConfig


class TestAimv2VisionConfigMS:
    def test_default_initialization(self):
        config = Aimv2VisionConfig()
        assert config.hidden_size == 1024
        assert config.num_attention_heads == 8
        assert config.patch_size == 14
        assert config.image_size == 224
        assert config.hidden_act == "silu"

    def test_custom_initialization(self):
        config = Aimv2VisionConfig(hidden_size=768, num_hidden_layers=12)
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12


class TestAimv2TextConfigMS:
    def test_default_initialization(self):
        config = Aimv2TextConfig()
        assert config.vocab_size == 49408
        assert config.hidden_size == 768
        assert config.num_attention_heads == 6
        assert config.max_position_embeddings == 77

    def test_custom_initialization(self):
        config = Aimv2TextConfig(vocab_size=1000, hidden_size=512)
        assert config.vocab_size == 1000
        assert config.hidden_size == 512


class TestAimv2ConfigMS:
    def test_default_initialization(self):
        config = Aimv2Config()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.projection_dim == 512

    def test_custom_sub_configs(self):
        config = Aimv2Config(
            vision_config={"hidden_size": 768},
            text_config={"hidden_size": 512},
        )
        assert config.vision_config.hidden_size == 768
        assert config.text_config.hidden_size == 512
