# AST decoupling config tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_audio_spectrogram_transformer import ASTConfig


class TestASTConfig:
    def test_default_initialization(self):
        config = ASTConfig()
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 12
        assert config.intermediate_size == 3072
        assert config.hidden_act == "gelu"
        assert config.patch_size == 16
        assert config.frequency_stride == 10
        assert config.time_stride == 10
        assert config.max_length == 1024
        assert config.num_mel_bins == 128
        assert getattr(config, "_attn_implementation", "eager") == "eager"
        assert getattr(config, "chunk_size_feed_forward", 0) == 0
        assert config.num_labels == 2

    def test_custom_initialization(self):
        config = ASTConfig(
            hidden_size=384,
            num_hidden_layers=6,
            num_attention_heads=6,
            intermediate_size=1536,
            max_length=512,
            num_mel_bins=64,
            num_labels=10,
        )
        assert config.hidden_size == 384
        assert config.num_hidden_layers == 6
        assert config.num_attention_heads == 6
        assert config.intermediate_size == 1536
        assert config.max_length == 512
        assert config.num_mel_bins == 64
        assert config.num_labels == 10
