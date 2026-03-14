# Aria decoupling config validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_aria import AriaConfig, AriaTextConfig


class TestAriaTextConfig:
    def test_default_initialization(self):
        config = AriaTextConfig()
        assert config.vocab_size == 32000
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 32
        assert config.moe_num_experts == 8
        assert config.moe_topk == 2
        assert config.moe_num_shared_experts == 2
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
        assert config.num_hidden_layers == 2
        assert config.moe_num_experts == 4


class TestAriaConfig:
    def test_default_initialization(self):
        config = AriaConfig()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.image_token_index == 9
        assert 1225 in config.projector_patch_to_query_dict
        assert 4900 in config.projector_patch_to_query_dict

    def test_custom_text_config(self):
        config = AriaConfig(text_config={"vocab_size": 2000, "hidden_size": 128})
        assert config.text_config.vocab_size == 2000
        assert config.text_config.hidden_size == 128
