# Copyright 2023 The HuggingFace Inc. team. All rights reserved.
# BLIP-2 解耦配置与模块验证（设计文档：测试用例生成模块）

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_blip_2 import (
    Blip2Config,
    Blip2QFormerConfig,
    Blip2VisionConfig,
)


class TestBlip2VisionConfig:
    def test_default_initialization(self):
        config = Blip2VisionConfig()
        assert config.hidden_size == 1408
        assert config.num_attention_heads == 16
        assert config.patch_size == 14
        assert config.image_size == 224
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_custom_initialization(self):
        config = Blip2VisionConfig(hidden_size=768, num_hidden_layers=12)
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12


class TestBlip2QFormerConfig:
    def test_default_initialization(self):
        config = Blip2QFormerConfig()
        assert config.vocab_size == 30522
        assert config.hidden_size == 768
        assert config.num_attention_heads == 12
        assert config.cross_attention_frequency == 2

    def test_custom_initialization(self):
        config = Blip2QFormerConfig(vocab_size=32000, hidden_size=512)
        assert config.vocab_size == 32000
        assert config.hidden_size == 512


class TestBlip2Config:
    def test_default_initialization(self):
        config = Blip2Config()
        assert hasattr(config, "vision_config")
        assert hasattr(config, "qformer_config")
        assert hasattr(config, "text_config")
        assert config.num_query_tokens == 32
        assert config.image_text_hidden_size == 256
        assert config.use_decoder_only_language_model in (True, False)

    def test_custom_sub_configs(self):
        config = Blip2Config(
            vision_config={"hidden_size": 768},
            qformer_config={"hidden_size": 512},
        )
        assert config.vision_config.hidden_size == 768
        assert config.qformer_config.hidden_size == 512
