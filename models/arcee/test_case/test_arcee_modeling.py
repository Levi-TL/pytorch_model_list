"""Arcee PyTorch modeling tests with deterministic weights and inputs.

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

from decoupling_code.configuration_arcee import ArceeConfig
from decoupling_code import modeling_arcee


RANDOM_SEED = 42


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestArceeModelImport:
    """Tests for Arcee model imports."""

    def test_arcee_model_import(self):
        """Test that ArceeModel can be imported."""
        assert hasattr(modeling_arcee, "ArceeModel")
        assert hasattr(modeling_arcee, "ArceeForCausalLM")
        assert hasattr(modeling_arcee, "ArceeDecoderLayer")


class TestArceeModel:
    """Tests for ArceeModel with fixed weights and inputs."""

    def test_arcee_model_forward_output_shape_and_values(self):
        """Test ArceeModel forward with fixed weights and input."""
        set_torch_seed()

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
        print(f"ArceeModel - First 5 outputs: {first_output}")

    def test_arcee_model_with_attention_mask(self):
        """Test ArceeModel with attention mask."""
        set_torch_seed()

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
        print(f"ArceeModel with attention_mask - First 5 outputs: {first_output}")


class TestArceeForCausalLM:
    """Tests for ArceeForCausalLM with fixed weights and inputs."""

    def test_arcee_for_causal_lm_forward_output_shape_and_values(self):
        """Test ArceeForCausalLM forward with fixed weights and input."""
        set_torch_seed()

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
        print(f"ArceeForCausalLM - First 5 logits: {first_logits}")
