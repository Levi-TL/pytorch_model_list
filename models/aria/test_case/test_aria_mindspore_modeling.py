# Aria MindSpore modeling validation

import sys
import os
import numpy as np

import pytest

pytestmark = pytest.mark.mindspore
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aria import AriaConfig, AriaTextConfig
from mindspore_code import modeling_aria


def _small_text_config():
    return AriaTextConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_num_experts=4,
        moe_topk=2,
    )


class TestAriaModelingMS:
    def test_import_modeling_aria(self):
        assert hasattr(modeling_aria, "AriaModel")
        assert hasattr(modeling_aria, "AriaTextModel")
        assert hasattr(modeling_aria, "AriaTextForCausalLM")
        assert hasattr(modeling_aria, "AriaForConditionalGeneration")

    def test_aria_text_model_construct_output_shape(self):
        config = _small_text_config()
        model = modeling_aria.AriaTextModel(config)
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(
            np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32)
        )
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_aria_text_for_causal_lm_construct_output_shape(self):
        config = _small_text_config()
        model = modeling_aria.AriaTextForCausalLM(config)
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(
            np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32)
        )
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)

    def test_aria_model_text_only_construct(self):
        config = AriaConfig(text_config=_small_text_config())
        model = modeling_aria.AriaModel(config)
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(
            np.random.randint(0, config.text_config.vocab_size, (batch_size, seq_len)).astype(np.int32)
        )
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.text_config.hidden_size)

    def test_aria_for_conditional_generation_construct(self):
        config = AriaConfig(text_config=_small_text_config())
        model = modeling_aria.AriaForConditionalGeneration(config)
        batch_size, seq_len = 2, 8
        input_ids = mindspore.Tensor(
            np.random.randint(0, config.text_config.vocab_size, (batch_size, seq_len)).astype(np.int32)
        )
        out = model(input_ids=input_ids, use_cache=False)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, seq_len, config.text_config.vocab_size)
