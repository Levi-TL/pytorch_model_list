"""AFMoE MindSpore modeling tests.

Tests for the converted MindSpore AFMoE model with fixed seed.
"""

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_afmoe import AfmoeConfig
from mindspore_code import modular_afmoe as modeling_afmoe


RANDOM_SEED = 42


def set_mindspore_seed(seed=RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestAfmoeModelingImportMS:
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


class TestAfmoeModelMS:
    """MindSpore tests for AfmoeModel with fixed seed."""

    def test_afmoe_model_construct_output_shape(self):
        """Test AfmoeModel construct pass with deterministic input."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"AfmoeModel MS - First 5 outputs: {first_output}")

    def test_afmoe_model_with_attention_mask(self):
        """Test AfmoeModel with attention mask."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = mint.ones((batch_size, seq_len), dtype=mindspore.int64)
        # Mask out second half of first sequence
        attention_mask[0, 8:] = 0

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)


class TestAfmoeForCausalLMMS:
    """MindSpore tests for AfmoeForCausalLM with fixed seed."""

    def test_afmoe_for_causal_lm_construct_output_shape(self):
        """Test AfmoeForCausalLM construct pass."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        assert tuple(outputs.logits.shape) == (batch_size, seq_len, config.vocab_size)

        first_output = outputs.logits[0, 0, :5].asnumpy()
        print(f"AfmoeForCausalLM MS - First 5 outputs: {first_output}")


class TestAfmoeEmbeddingsMS:
    """Test low-level components."""

    def test_afmoe_rms_norm(self):
        """Test AfmoeRMSNorm."""
        set_mindspore_seed()

        hidden_size = 128
        rms_norm = modeling_afmoe.AfmoeRMSNorm(hidden_size, eps=1e-6)

        batch_size, seq_len = 2, 16
        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, hidden_size).asnumpy())

        output = rms_norm(hidden_states)

        assert tuple(output.shape) == (batch_size, seq_len, hidden_size)

    def test_afmoe_mlp(self):
        """Test AfmoeMLP."""
        set_mindspore_seed()

        config = AfmoeConfig(
            hidden_size=128,
            intermediate_size=256,
            hidden_act="silu",
        )
        mlp = modeling_afmoe.AfmoeMLP(config)

        batch_size, seq_len = 2, 16
        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, config.hidden_size).asnumpy())

        output = mlp(hidden_states)

        assert tuple(output.shape) == (batch_size, seq_len, config.hidden_size)


class TestAfmoeAttentionMS:
    """Test attention components."""

    def test_afmoe_attention_exists(self):
        """Test AfmoeAttention class exists and can be instantiated."""
        set_mindspore_seed()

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


class TestAfmoeMoEMS:
    """Test MoE components."""

    def test_afmoe_moe_construct(self):
        """Test AfmoeMoE construct pass."""
        set_mindspore_seed()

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
        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, hidden_size).asnumpy())

        output = moe(hidden_states)

        assert tuple(output.shape) == (batch_size, seq_len, hidden_size)


class TestAfmoeConfigMS:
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
