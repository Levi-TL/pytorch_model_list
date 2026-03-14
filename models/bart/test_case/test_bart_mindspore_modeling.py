# BART MindSpore modeling tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_bart import BartConfig
from mindspore_code import modeling_bart


class TestBartMindSporeModeling:
    def test_import_modeling(self):
        assert hasattr(modeling_bart, "BartModel")
        assert hasattr(modeling_bart, "BartEncoder")
        assert hasattr(modeling_bart, "BartDecoder")
        assert hasattr(modeling_bart, "BartForConditionalGeneration")

    def test_bart_model_forward_output_shape(self):
        config = BartConfig(encoder_layers=2, decoder_layers=2)
        model = modeling_bart.BartModel(config)
        batch_size, seq_len = 2, 12
        input_ids = mint.randint(0, config.vocab_size - 1, (batch_size, seq_len))
        out = model(input_ids=input_ids)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.d_model)

    def test_bart_encoder_forward(self):
        config = BartConfig(encoder_layers=2)
        model = modeling_bart.BartEncoder(config)
        input_ids = mint.randint(0, 1000, (2, 10))
        out = model(input_ids=input_ids)
        assert out.last_hidden_state.shape == (2, 10, config.d_model)

    def test_bart_for_conditional_generation_forward(self):
        config = BartConfig(encoder_layers=2, decoder_layers=2)
        model = modeling_bart.BartForConditionalGeneration(config)
        input_ids = mint.randint(0, 1000, (2, 8))
        out = model(input_ids=input_ids)
        assert hasattr(out, "logits")
        assert out.logits.shape == (2, 8, config.vocab_size)
