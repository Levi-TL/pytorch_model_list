# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# AFMoE decoupling config validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_afmoe import AfmoeConfig


class TestAfmoeConfig:
    def test_default_initialization(self):
        config = AfmoeConfig()
        assert config.vocab_size == 200192
        assert config.hidden_size == 2048
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 16
        assert config.num_experts == 64
        assert config.num_experts_per_tok == 6
        assert config.sliding_window == 1024
        assert getattr(config, "_attn_implementation", "eager") == "eager"
        assert len(config.layer_types) == config.num_hidden_layers

    def test_mini_config(self):
        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            num_shared_experts=1,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 128
        assert config.num_hidden_layers == 2
        assert config.num_experts == 4
        assert len(config.layer_types) == 2
