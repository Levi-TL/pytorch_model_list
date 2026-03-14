# BERT decoupling config tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_bert import BertConfig


class TestBertConfig:
    def test_default_initialization(self):
        config = BertConfig()
        assert config.vocab_size == 30522
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 12
        assert config.intermediate_size == 3072
        assert config.hidden_act == "gelu"
        assert config.max_position_embeddings == 512
        assert config.type_vocab_size == 2
        assert config.layer_norm_eps == 1e-12
        assert getattr(config, "_attn_implementation", "eager") == "eager"
        assert getattr(config, "chunk_size_feed_forward", 0) == 0

    def test_custom_initialization(self):
        config = BertConfig(
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=512,
            num_labels=3,
        )
        assert config.hidden_size == 256
        assert config.num_hidden_layers == 4
        assert config.num_attention_heads == 4
        assert config.intermediate_size == 512
        assert config.num_labels == 3
