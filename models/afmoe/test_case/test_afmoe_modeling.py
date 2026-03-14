# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# AFMoE decoupling modeling import and forward shape validation

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_afmoe import AfmoeConfig
from decoupling_code import modular_afmoe


class TestAfmoeModelingImport:
    def test_import_modular_afmoe(self):
        assert hasattr(modular_afmoe, "AfmoeModel")
        assert hasattr(modular_afmoe, "AfmoeForCausalLM")
        assert hasattr(modular_afmoe, "AfmoePreTrainedModel")


class TestAfmoeModelForward:
    def test_afmoe_model_forward_output_shape(self):
        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            num_shared_experts=1,
        )
        model = modular_afmoe.AfmoeModel(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_afmoe_for_causal_lm_forward_output_shape(self):
        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            num_shared_experts=1,
        )
        model = modular_afmoe.AfmoeForCausalLM(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)
