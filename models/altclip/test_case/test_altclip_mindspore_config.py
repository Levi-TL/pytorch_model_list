# AltCLIP MindSpore config tests

import sys
import os
import pytest

pytestmark = pytest.mark.mindspore

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_altclip import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig


class TestAltCLIPMindSporeVisionConfig:
    def test_default_initialization(self):
        config = AltCLIPVisionConfig()
        assert config.hidden_size == 768
        assert config.num_attention_heads == 12
        assert config.patch_size == 32
        assert config.image_size == 224


class TestAltCLIPMindSporeTextConfig:
    def test_default_initialization(self):
        config = AltCLIPTextConfig()
        assert config.vocab_size == 250002
        assert config.hidden_size == 1024
        assert config.project_dim == 768
        assert config.chunk_size_feed_forward == 0


class TestAltCLIPMindSporeConfig:
    def test_default_initialization(self):
        config = AltCLIPConfig()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.projection_dim == 768
