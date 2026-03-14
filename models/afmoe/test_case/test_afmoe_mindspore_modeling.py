# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# AFMoE MindSpore modeling validation

import sys
import os
import numpy as np

import pytest

pytestmark = pytest.mark.mindspore
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_afmoe import AfmoeConfig
from mindspore_code import modular_afmoe


class TestAfmoeModelingMS:
    def test_import_modular_afmoe(self):
        assert hasattr(modular_afmoe, "AfmoeModel")
        assert hasattr(modular_afmoe, "AfmoeForCausalLM")

    def test_afmoe_model_construct_output_shape(self):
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
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32))
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_afmoe_for_causal_lm_construct_output_shape(self):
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
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32))
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)
