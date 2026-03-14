# AST MindSpore config tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_audio_spectrogram_transformer import ASTConfig


class TestASTConfigMS:
    def test_default_initialization(self):
        config = ASTConfig()
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 12
        assert config.intermediate_size == 3072
        assert getattr(config, "_attn_implementation", "eager") == "eager"
        assert config.max_length == 1024
        assert config.num_mel_bins == 128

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
        assert config.num_labels == 10
