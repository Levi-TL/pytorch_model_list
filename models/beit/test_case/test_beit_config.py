# BEiT decoupling config tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_beit import BeitConfig


class TestBeitConfig:
    def test_default_initialization(self):
        config = BeitConfig()
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 12
        assert config.intermediate_size == 3072
        assert config.hidden_act == "gelu"
        assert config.image_size == 224
        assert config.patch_size == 16
        assert config.num_channels == 3
        assert config.use_mean_pooling is True
        assert getattr(config, "_attn_implementation", "eager") == "eager"
        assert config.num_labels == 1000

    def test_custom_initialization(self):
        config = BeitConfig(
            hidden_size=384,
            num_hidden_layers=4,
            num_attention_heads=6,
            intermediate_size=1024,
            image_size=128,
            patch_size=16,
            num_labels=10,
        )
        assert config.hidden_size == 384
        assert config.num_hidden_layers == 4
        assert config.num_attention_heads == 6
        assert config.intermediate_size == 1024
        assert config.image_size == 128
        assert config.num_labels == 10
