# Copyright 2025 HuggingFace Inc. and the Swiss AI Initiative. All rights reserved.
# Apertus decoupling config validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_apertus import ApertusConfig


class TestApertusConfig:
    def test_default_initialization(self):
        config = ApertusConfig()
        assert config.vocab_size == 131072
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 32
        assert config.intermediate_size == 14336
        assert config.hidden_act == "xielu"
        assert config.max_position_embeddings == 65536
        assert config.pad_token_id == 3
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_mini_config(self):
        config = ApertusConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=256,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 128
        assert config.num_hidden_layers == 2
        assert config.num_attention_heads == 4
        assert config.num_key_value_heads == 2
