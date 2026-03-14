# ALBERT decoupling config tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_albert import AlbertConfig


class TestAlbertConfig:
    def test_default_initialization(self):
        config = AlbertConfig()
        assert config.vocab_size == 30000
        assert config.embedding_size == 128
        assert config.hidden_size == 4096
        assert config.num_hidden_layers == 12
        assert config.num_hidden_groups == 1
        assert config.num_attention_heads == 64
        assert config.intermediate_size == 16384
        assert config.inner_group_num == 1
        assert config.hidden_act == "gelu_new"
        assert config.max_position_embeddings == 512
        assert config.type_vocab_size == 2
        assert config.layer_norm_eps == 1e-12
        assert getattr(config, "_attn_implementation", "eager") == "eager"
        assert getattr(config, "chunk_size_feed_forward", 0) == 0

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
        assert config.num_attention_heads == 12
        assert config.intermediate_size == 3072
        assert config.num_labels == 3
