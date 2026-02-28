# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
# 针对解耦后 PyTorch 与 MindSpore 的验证用例（设计文档：测试用例生成模块）

import sys
import os

import pytest
import torch

# 保证可导入项目内 decoupling_code
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_llama4 import (
    Llama4Config,
    Llama4TextConfig,
    Llama4VisionConfig,
)


class TestLlama4VisionConfig:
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


class TestLlama4TextConfig:
    def test_default_initialization(self):
        config = Llama4TextConfig()
        assert config.vocab_size == 202048
        assert config.hidden_size == 5120
        assert config.num_attention_heads == 40
        assert config.num_key_value_heads == 8

    def test_custom_initialization(self):
        config = Llama4TextConfig(
            vocab_size=32000,
            hidden_size=2048,
            num_hidden_layers=24,
        )
        assert config.vocab_size == 32000
        assert config.hidden_size == 2048
        assert config.num_hidden_layers == 24

    def test_layer_types_length(self):
        config = Llama4TextConfig(num_hidden_layers=8)
        assert len(config.layer_types) == 8
        assert len(config.no_rope_layers) == 8


class TestLlama4Config:
    def test_default_initialization(self):
        config = Llama4Config()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "text_config")
        assert config.vision_config is not None
        assert config.text_config is not None
        assert config.image_token_index == 200092
        assert config.boi_token_index == 200080
        assert config.eoi_token_index == 200081

    def test_vision_config_type(self):
        config = Llama4Config()
        assert isinstance(config.vision_config, Llama4VisionConfig)

    def test_text_config_type(self):
        config = Llama4Config()
        assert isinstance(config.text_config, Llama4TextConfig)

    def test_custom_sub_configs(self):
        config = Llama4Config(
            vision_config={"hidden_size": 512, "num_attention_heads": 8},
            text_config={"hidden_size": 1024, "num_hidden_layers": 4},
        )
        assert config.vision_config.hidden_size == 512
        assert config.text_config.hidden_size == 1024
        assert config.text_config.num_hidden_layers == 4
