# Aria MindSpore config validation

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aria import AriaConfig, AriaTextConfig


class TestAriaTextConfigMS:
    def test_default_initialization(self):
        config = AriaTextConfig()
        assert config.vocab_size == 32000
        assert config.hidden_size == 4096
        assert config.moe_num_experts == 8
        assert config.moe_topk == 2
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_mini_config(self):
        config = AriaTextConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            moe_num_experts=4,
            moe_topk=2,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 64
        assert config.moe_num_experts == 4


class TestAriaConfigMS:
    def test_default_initialization(self):
        config = AriaConfig()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.image_token_index == 9
