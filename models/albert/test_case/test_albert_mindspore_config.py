# ALBERT MindSpore config tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_albert import AlbertConfig


class TestAlbertConfigMS:
    def test_default_initialization(self):
        config = AlbertConfig()
        assert config.vocab_size == 30000
        assert config.embedding_size == 128
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 64
        assert getattr(config, "_attn_implementation", "eager") == "eager"

    def test_custom_initialization(self):
        config = AlbertConfig(
            hidden_size=768,
            num_hidden_layers=6,
            num_attention_heads=12,
            intermediate_size=3072,
            num_labels=3,
        )
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 6
        assert config.num_labels == 3
