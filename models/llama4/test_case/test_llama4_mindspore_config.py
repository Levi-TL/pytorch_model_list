# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
# 校验 mindspore_code 配置与 decoupling_code 行为一致（仅测配置，不依赖 mindspore 运行时）

import sys
import os

import pytest

# 与 test_llama4.py 一致
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_llama4 import (
    Llama4Config,
    Llama4TextConfig,
    Llama4VisionConfig,
)


class TestMindSporeLlama4VisionConfig:
    def test_default_initialization(self):
        config = Llama4VisionConfig()
        assert config.hidden_size == 768
        assert config.num_attention_heads == 16
        assert config.patch_size == 14
        assert config.image_size == 448

    def test_custom_initialization(self):
        config = Llama4VisionConfig(
            hidden_size=1024,
            num_hidden_layers=12,
            patch_size=7,
        )
        assert config.hidden_size == 1024
        assert config.num_hidden_layers == 12
        assert config.patch_size == 7


class TestMindSporeLlama4TextConfig:
    def test_default_initialization(self):
        config = Llama4TextConfig()
        assert config.vocab_size == 202048
        assert config.hidden_size == 5120
        assert config.num_attention_heads == 40
        assert config.num_key_value_heads == 8

    def test_layer_types_length(self):
        config = Llama4TextConfig(num_hidden_layers=8)
        assert len(config.layer_types) == 8
        assert len(config.no_rope_layers) == 8


class TestMindSporeLlama4Config:
    def test_default_initialization(self):
        config = Llama4Config()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.image_token_index == 200092
        assert config.boi_token_index == 200080
        assert config.eoi_token_index == 200081

    def test_custom_sub_configs(self):
        config = Llama4Config(
            vision_config={"hidden_size": 512, "num_attention_heads": 8},
            text_config={"hidden_size": 1024, "num_hidden_layers": 4},
        )
        assert config.vision_config.hidden_size == 512
        assert config.text_config.hidden_size == 1024
        assert config.text_config.num_hidden_layers == 4
