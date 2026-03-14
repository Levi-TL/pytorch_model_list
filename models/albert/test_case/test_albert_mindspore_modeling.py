# ALBERT MindSpore modeling import and forward output shape tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_albert import AlbertConfig
from mindspore_code import modeling_albert


class TestAlbertMindSporeModeling:
    def test_import_modeling(self):
        assert hasattr(modeling_albert, "AlbertModel")
        assert hasattr(modeling_albert, "AlbertForMaskedLM")
        assert hasattr(modeling_albert, "AlbertForSequenceClassification")

    def test_albert_model_construct_output_shape(self):
        config = AlbertConfig(hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512)
        model = modeling_albert.AlbertModel(config)
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        out = model(input_ids=input_ids)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert out.pooler_output.shape == (batch_size, config.hidden_size)

    def test_albert_model_with_attention_mask(self):
        config = AlbertConfig(hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512)
        model = modeling_albert.AlbertModel(config)
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = mint.ones((batch_size, seq_len))
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_albert_for_masked_lm_construct_output_shape(self):
        config = AlbertConfig(hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512)
        model = modeling_albert.AlbertForMaskedLM(config)
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        out = model(input_ids=input_ids)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)
