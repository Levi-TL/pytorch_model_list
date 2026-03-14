# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# Arcee MindSpore modeling validation

import sys
import os
import numpy as np

import pytest

pytestmark = pytest.mark.mindspore
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_arcee import ArceeConfig
from mindspore_code import modeling_arcee


class TestArceeModelingMS:
    def test_import_modeling_arcee(self):
        assert hasattr(modeling_arcee, "ArceeModel")
        assert hasattr(modeling_arcee, "ArceeForCausalLM")
        assert hasattr(modeling_arcee, "ArceePreTrainedModel")
        assert hasattr(modeling_arcee, "ArceeForSequenceClassification")
        assert hasattr(modeling_arcee, "ArceeForQuestionAnswering")
        assert hasattr(modeling_arcee, "ArceeForTokenClassification")

    def test_arcee_model_construct_output_shape(self):
        config = ArceeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=256,
        )
        model = modeling_arcee.ArceeModel(config)
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(
            np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32)
        )
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_arcee_for_causal_lm_construct_output_shape(self):
        config = ArceeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=256,
        )
        model = modeling_arcee.ArceeForCausalLM(config)
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(
            np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32)
        )
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)
