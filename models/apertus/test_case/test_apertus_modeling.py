# Copyright 2025 HuggingFace Inc. and the Swiss AI Initiative. All rights reserved.
# Apertus decoupling modeling import and forward shape validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_apertus import ApertusConfig
from decoupling_code import modeling_apertus


class TestApertusModelingImport:
    def test_import_modeling_apertus(self):
        assert hasattr(modeling_apertus, "ApertusModel")
        assert hasattr(modeling_apertus, "ApertusForCausalLM")
        assert hasattr(modeling_apertus, "ApertusPreTrainedModel")
        assert hasattr(modeling_apertus, "ApertusForTokenClassification")


class TestApertusModelForward:
    def test_apertus_model_forward_output_shape(self):
        config = ApertusConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=256,
        )
        model = modeling_apertus.ApertusModel(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_apertus_for_causal_lm_forward_output_shape(self):
        config = ApertusConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=256,
        )
        model = modeling_apertus.ApertusForCausalLM(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)
