"""AFMoE PyTorch modeling tests.

Tests for the decoupled PyTorch AFMoE model with fixed seed for reproducibility.
"""

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_afmoe import AfmoeConfig
from decoupling_code import modular_afmoe as modeling_afmoe


RANDOM_SEED = 42


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestAfmoeModelingImport:
    """Test that model classes can be imported."""

    def test_import_afmoe_model(self):
        """Test AfmoeModel can be imported."""
        assert hasattr(modeling_afmoe, "AfmoeModel")

    def test_import_afmoe_for_causal_lm(self):
        """Test AfmoeForCausalLM can be imported."""
        assert hasattr(modeling_afmoe, "AfmoeForCausalLM")

    def test_import_afmoe_pre_trained_model(self):
        """Test AfmoePreTrainedModel can be imported."""
        assert hasattr(modeling_afmoe, "AfmoePreTrainedModel")


class TestAfmoeModel:
    """PyTorch tests for AfmoeModel with fixed seed."""

    def test_afmoe_model_forward_output_shape(self):
        """Test AfmoeModel forward pass with deterministic input."""
        set_torch_seed()

        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            num_dense_layers=2,
            max_position_embeddings=128,
            rope_theta=10000.0,
        )
        model = modeling_afmoe.AfmoeModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"AfmoeModel - First 5 outputs: {first_output}")

    def test_afmoe_model_with_attention_mask(self):
        """Test AfmoeModel with attention mask."""
        set_torch_seed()

        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            num_dense_layers=2,
            max_position_embeddings=128,
            rope_theta=10000.0,
        )
        model = modeling_afmoe.AfmoeModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask[0, 8:] = 0  # Mask out second half of first sequence

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)


class TestAfmoeForCausalLM:
    """PyTorch tests for AfmoeForCausalLM with fixed seed."""

    def test_afmoe_for_causal_lm_forward_output_shape(self):
        """Test AfmoeForCausalLM forward pass."""
        set_torch_seed()

        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=256,
            moe_intermediate_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            num_dense_layers=2,
            max_position_embeddings=128,
            rope_theta=10000.0,
        )
        model = modeling_afmoe.AfmoeForCausalLM(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)

        first_output = outputs.logits[0, 0, :5].numpy()
        print(f"AfmoeForCausalLM - First 5 outputs: {first_output}")


class TestAfmoeEmbeddings:
    """Test low-level components."""

    def test_afmoe_rms_norm(self):
        """Test AfmoeRMSNorm."""
        set_torch_seed()

        hidden_size = 128
        rms_norm = modeling_afmoe.AfmoeRMSNorm(hidden_size, eps=1e-6)

        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)

        with torch.no_grad():
            output = rms_norm(hidden_states)

        assert output.shape == (batch_size, seq_len, hidden_size)

    def test_afmoe_mlp(self):
        """Test AfmoeMLP."""
        set_torch_seed()

        config = AfmoeConfig(
            hidden_size=128,
            intermediate_size=256,
            hidden_act="silu",
        )
        mlp = modeling_afmoe.AfmoeMLP(config)

        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)

        with torch.no_grad():
            output = mlp(hidden_states)

        assert output.shape == (batch_size, seq_len, config.hidden_size)


class TestAfmoeAttention:
    """Test attention components."""

    def test_afmoe_attention_exists(self):
        """Test AfmoeAttention class exists and can be instantiated."""
        set_torch_seed()

        config = AfmoeConfig(
            hidden_size=128,
            num_attention_heads=4,
            num_key_value_heads=4,
            attention_dropout=0.0,
            rope_theta=10000.0,
            max_position_embeddings=128,
        )
        layer_idx = 0
        attention = modeling_afmoe.AfmoeAttention(config, layer_idx)
        
        # Just verify it was created with correct attributes
        assert attention.config.num_attention_heads == config.num_attention_heads
        assert attention.config.hidden_size == config.hidden_size
        assert attention.layer_idx == layer_idx


class TestAfmoeMoE:
    """Test MoE components."""

    def test_afmoe_moe_forward(self):
        """Test AfmoeMoE forward pass."""
        set_torch_seed()

        config = AfmoeConfig(
            hidden_size=128,
            moe_intermediate_size=128,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            hidden_act="silu",
            route_scale=1.0,
        )
        moe = modeling_afmoe.AfmoeMoE(config)

        batch_size, seq_len, hidden_size = 2, 16, 128
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)

        with torch.no_grad():
            output = moe(hidden_states)

        assert output.shape == (batch_size, seq_len, hidden_size)


class TestAfmoeConfig:
    """Test AfmoeConfig."""

    def test_config_creation(self):
        """Test creating config with small values."""
        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=128,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 64
        assert config.num_hidden_layers == 2
