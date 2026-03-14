# BART decoupling config tests

import sys
import os

import pytest
import torch

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_bart import BartConfig


class TestBartConfig:
    def test_default_initialization(self):
        config = BartConfig()
        assert config.vocab_size == 50265
        assert config.d_model == 1024
        assert config.encoder_layers == 12
        assert config.decoder_layers == 12
        assert config.encoder_attention_heads == 16
        assert config.decoder_attention_heads == 16
        assert config.pad_token_id == 1
        assert config.eos_token_id == 2
        assert config.decoder_start_token_id == 2
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_custom_initialization(self):
        config = BartConfig(
            vocab_size=1000,
            d_model=256,
            encoder_layers=4,
            decoder_layers=4,
        )
        assert config.vocab_size == 1000
        assert config.d_model == 256
        assert config.encoder_layers == 4
        assert config.decoder_layers == 4
        assert config.hidden_size == 256
