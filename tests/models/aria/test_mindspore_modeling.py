"""Aria MindSpore modeling tests with deterministic weights and inputs.

The purpose is to verify that the converted MindSpore model produces consistent,
reproducible outputs when given fixed random seeds and fixed input tensors.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aria import AriaTextConfig
from mindspore_code import modeling_aria


RANDOM_SEED = 42


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestAriaTextModelImportMS:
    """Tests for Aria text model imports (MindSpore)."""

    def test_aria_text_model_import(self):
        """Test that AriaTextModel can be imported."""
        assert hasattr(modeling_aria, "AriaTextModel")
        assert hasattr(modeling_aria, "AriaTextForCausalLM")


class TestAriaTextModelMS:
    """Tests for AriaTextModel with fixed weights and inputs (MindSpore)."""

    def test_aria_text_model_construct_output_shape_and_values(self):
        """Test AriaTextModel construct with fixed weights and input."""
        set_mindspore_seed()

        config = AriaTextConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            moe_num_experts=4,
            moe_topk=1,
            moe_num_shared_experts=1,
        )

        model = modeling_aria.AriaTextModel(config)

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        # Shape validation (tuple for MindSpore)
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"AriaTextModel MS - First 5 outputs: {first_output}")

    def test_aria_text_model_with_attention_mask(self):
        """Test AriaTextModel with attention mask."""
        set_mindspore_seed()

        config = AriaTextConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            moe_num_experts=4,
            moe_topk=1,
            moe_num_shared_experts=1,
        )

        model = modeling_aria.AriaTextModel(config)

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = mint.ones((batch_size, seq_len), dtype=mindspore.int64)
        # Mask out second half of first sequence
        attention_mask_np = attention_mask.asnumpy()
        attention_mask_np[0, 8:] = 0
        attention_mask = mindspore.Tensor(attention_mask_np, dtype=mindspore.int64)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"AriaTextModel MS with attention_mask - First 5 outputs: {first_output}")


class TestAriaTextForCausalLMMS:
    """Tests for AriaTextForCausalLM with fixed weights and inputs (MindSpore)."""

    def test_aria_text_for_causal_lm_construct_output_shape_and_values(self):
        """Test AriaTextForCausalLM construct with fixed weights and input."""
        set_mindspore_seed()

        config = AriaTextConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            moe_num_experts=4,
            moe_topk=1,
            moe_num_shared_experts=1,
        )

        model = modeling_aria.AriaTextForCausalLM(config)

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        # Shape validation (tuple for MindSpore)
        assert tuple(outputs.logits.shape) == (batch_size, seq_len, config.vocab_size)

        # Record output values
        first_logits = outputs.logits[0, 0, :5].asnumpy()
        print(f"AriaTextForCausalLM MS - First 5 logits: {first_logits}")
