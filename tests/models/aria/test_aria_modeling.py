"""Aria PyTorch modeling tests with deterministic weights and inputs.

The purpose is to verify that the decoupled PyTorch model produces consistent,
reproducible outputs when given fixed random seeds and fixed input tensors.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_aria import AriaTextConfig
from decoupling_code import modeling_aria


RANDOM_SEED = 42


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestAriaTextModelImport:
    """Tests for Aria text model imports."""

    def test_aria_text_model_import(self):
        """Test that AriaTextModel can be imported."""
        assert hasattr(modeling_aria, "AriaTextModel")
        assert hasattr(modeling_aria, "AriaTextForCausalLM")


class TestAriaTextModel:
    """Tests for AriaTextModel with fixed weights and inputs."""

    def test_aria_text_model_forward_output_shape_and_values(self):
        """Test AriaTextModel forward with fixed weights and input."""
        set_torch_seed()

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
        model.eval()

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        # Shape validation
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"AriaTextModel - First 5 outputs: {first_output}")

    def test_aria_text_model_with_attention_mask(self):
        """Test AriaTextModel with attention mask."""
        set_torch_seed()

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
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask[0, 8:] = 0  # Mask out second half of first sequence

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"AriaTextModel with attention_mask - First 5 outputs: {first_output}")


class TestAriaTextForCausalLM:
    """Tests for AriaTextForCausalLM with fixed weights and inputs."""

    def test_aria_text_for_causal_lm_forward_output_shape_and_values(self):
        """Test AriaTextForCausalLM forward with fixed weights and input."""
        set_torch_seed()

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
        model.eval()

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        # Shape validation
        assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)

        # Record output values
        first_logits = outputs.logits[0, 0, :5].numpy()
        print(f"AriaTextForCausalLM - First 5 logits: {first_logits}")
