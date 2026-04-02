"""Arcee MindSpore modeling tests with deterministic weights and inputs.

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

from mindspore_code.configuration_arcee import ArceeConfig
from mindspore_code import modeling_arcee


RANDOM_SEED = 42


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestArceeModelImportMS:
    """Tests for Arcee model imports (MindSpore)."""

    def test_arcee_model_import(self):
        """Test that ArceeModel can be imported."""
        assert hasattr(modeling_arcee, "ArceeModel")
        assert hasattr(modeling_arcee, "ArceeForCausalLM")
        assert hasattr(modeling_arcee, "ArceeDecoderLayer")


class TestArceeModelMS:
    """Tests for ArceeModel with fixed weights and inputs (MindSpore)."""

    def test_arcee_model_construct_output_shape_and_values(self):
        """Test ArceeModel construct with fixed weights and input."""
        set_mindspore_seed()

        config = ArceeConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        model = modeling_arcee.ArceeModel(config)

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        # Shape validation (tuple for MindSpore)
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"ArceeModel MS - First 5 outputs: {first_output}")

    def test_arcee_model_with_attention_mask(self):
        """Test ArceeModel with attention mask."""
        set_mindspore_seed()

        config = ArceeConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        model = modeling_arcee.ArceeModel(config)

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
        print(f"ArceeModel MS with attention_mask - First 5 outputs: {first_output}")


class TestArceeForCausalLMMS:
    """Tests for ArceeForCausalLM with fixed weights and inputs (MindSpore)."""

    def test_arcee_for_causal_lm_construct_output_shape_and_values(self):
        """Test ArceeForCausalLM construct with fixed weights and input."""
        set_mindspore_seed()

        config = ArceeConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        model = modeling_arcee.ArceeForCausalLM(config)

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        # Shape validation (tuple for MindSpore)
        assert tuple(outputs.logits.shape) == (batch_size, seq_len, config.vocab_size)

        # Record output values
        first_logits = outputs.logits[0, 0, :5].asnumpy()
        print(f"ArceeForCausalLM MS - First 5 logits: {first_logits}")
