# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# Arcee decoupling config validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_arcee import ArceeConfig


class TestArceeConfig:
    def test_default_initialization(self):
        config = ArceeConfig()
        assert config.vocab_size == 32000
        assert config.hidden_size == 2560
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 32
        assert config.intermediate_size == 18432
        assert config.hidden_act == "relu2"
        assert config.max_position_embeddings == 4096
        assert config.bos_token_id == 128000
        assert config.eos_token_id == 128001
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_mini_config(self):
        config = ArceeConfig(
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
