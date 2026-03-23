"""Tests for LLaMA modeling components."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
import numpy as np

from configuration_llama import LlamaConfig
from modeling_llama import (
    LlamaModel,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
    LlamaAttention,
    LlamaMLP,
    LlamaDecoderLayer,
)
from utils import rotate_half, apply_rotary_pos_emb, repeat_kv


@pytest.mark.pytorch
class TestLlamaRMSNorm:
    """Test cases for LlamaRMSNorm."""

    def test_rmsnorm_shape(self):
        """Test RMSNorm output shape matches input."""
        hidden_size = 768
        rms_norm = LlamaRMSNorm(hidden_size, eps=1e-6)
        
        batch_size, seq_len = 2, 16
        x = torch.randn(batch_size, seq_len, hidden_size)
        output = rms_norm(x)
        
        assert output.shape == x.shape

    def test_rmsnorm_values(self):
        """Test RMSNorm produces expected values."""
        hidden_size = 4
        rms_norm = LlamaRMSNorm(hidden_size, eps=1e-6)
        rms_norm.weight.data.fill_(1.0)
        
        # All ones input
        x = torch.ones(1, 1, hidden_size)
        output = rms_norm(x)
        
        # RMS of all-ones vector = 1, so normalized = 1 / 1 = 1
        expected = torch.ones(1, 1, hidden_size)
        assert torch.allclose(output, expected, atol=1e-5)

    def test_rmsnorm_eps(self):
        """Test RMSNorm epsilon prevents division by zero."""
        hidden_size = 4
        eps = 1e-3
        rms_norm = LlamaRMSNorm(hidden_size, eps=eps)
        
        # Zero input
        x = torch.zeros(1, 1, hidden_size)
        output = rms_norm(x)
        
        # Should not produce NaN due to eps
        assert not torch.isnan(output).any()

    def test_rmsnorm_learnable_weight(self):
        """Test RMSNorm weight is learnable."""
        hidden_size = 8
        rms_norm = LlamaRMSNorm(hidden_size)
        
        assert rms_norm.weight.requires_grad
        assert rms_norm.weight.shape == (hidden_size,)


@pytest.mark.pytorch
class TestLlamaRotaryEmbedding:
    """Test cases for RoPE (Rotary Position Embeddings)."""

    def test_rope_output_shape(self):
        """Test RoPE produces correct output shapes."""
        config = LlamaConfig(
            hidden_size=64,
            num_attention_heads=4,
            head_dim=16,
            max_position_embeddings=128,
        )
        rope = LlamaRotaryEmbedding(config)
        
        batch_size, seq_len, hidden_size = 2, 10, 64
        x = torch.randn(batch_size, seq_len, hidden_size)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        
        cos, sin = rope(x, position_ids)
        
        expected_shape = (batch_size, seq_len, config.head_dim)
        assert cos.shape == expected_shape
        assert sin.shape == expected_shape

    def test_rope_values_range(self):
        """Test RoPE outputs are in valid range."""
        config = LlamaConfig(
            hidden_size=64,
            num_attention_heads=4,
            head_dim=16,
        )
        rope = LlamaRotaryEmbedding(config)
        
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, config.hidden_size)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        
        cos, sin = rope(x, position_ids)
        
        # cos and sin should be in [-1, 1]
        assert (cos >= -1.0).all() and (cos <= 1.0).all()
        assert (sin >= -1.0).all() and (sin <= 1.0).all()

    def test_rope_position_sensitivity(self):
        """Test that different positions produce different embeddings."""
        config = LlamaConfig(
            hidden_size=64,
            num_attention_heads=4,
            head_dim=16,
        )
        rope = LlamaRotaryEmbedding(config)
        
        x = torch.randn(1, 2, config.hidden_size)
        position_ids = torch.tensor([[0, 1]])
        
        cos, sin = rope(x, position_ids)
        
        # Position 0 and 1 should have different embeddings
        assert not torch.allclose(cos[:, 0, :], cos[:, 1, :], atol=1e-5)


@pytest.mark.pytorch
class TestRotateHalf:
    """Test cases for rotate_half utility function."""

    def test_rotate_half_shape(self):
        """Test rotate_half preserves shape."""
        x = torch.randn(2, 4, 8)
        output = rotate_half(x)
        assert output.shape == x.shape

    def test_rotate_half_values(self):
        """Test rotate_half produces expected values."""
        # Test with simple values: [1, 2, 3, 4] -> [-3, -4, 1, 2]
        x = torch.tensor([[[1.0, 2.0, 3.0, 4.0]]])
        output = rotate_half(x)
        expected = torch.tensor([[[-3.0, -4.0, 1.0, 2.0]]])
        assert torch.allclose(output, expected)


@pytest.mark.pytorch
class TestApplyRotaryPosEmb:
    """Test cases for apply_rotary_pos_emb."""

    def test_apply_rope_shape(self):
        """Test RoPE application preserves shape."""
        batch, heads, seq_len, head_dim = 2, 4, 10, 16
        q = torch.randn(batch, heads, seq_len, head_dim)
        k = torch.randn(batch, heads, seq_len, head_dim)
        cos = torch.randn(batch, seq_len, head_dim)
        sin = torch.randn(batch, seq_len, head_dim)
        
        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin)
        
        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape


@pytest.mark.pytorch
class TestRepeatKV:
    """Test cases for repeat_kv (GQA helper)."""

    def test_repeat_kv_shape(self):
        """Test repeat_kv produces correct output shape."""
        batch = 2
        num_kv_heads = 2
        num_attention_heads = 8
        seq_len = 10
        head_dim = 16
        
        hidden_states = torch.randn(batch, num_kv_heads, seq_len, head_dim)
        n_rep = num_attention_heads // num_kv_heads  # 4
        
        output = repeat_kv(hidden_states, n_rep)
        
        expected_shape = (batch, num_attention_heads, seq_len, head_dim)
        assert output.shape == expected_shape

    def test_repeat_kv_no_repeat(self):
        """Test repeat_kv with n_rep=1 returns unchanged."""
        hidden_states = torch.randn(2, 4, 10, 16)
        output = repeat_kv(hidden_states, 1)
        
        assert torch.allclose(output, hidden_states)


@pytest.mark.pytorch
class TestLlamaAttention:
    """Test cases for LlamaAttention (GQA)."""

    def test_attention_output_shape(self):
        """Test attention produces correct output shape."""
        config = LlamaConfig(
            hidden_size=256,
            num_attention_heads=8,
            num_key_value_heads=4,  # GQA
            head_dim=32,
        )
        attention = LlamaAttention(config, layer_idx=0)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        
        # Create dummy position embeddings
        head_dim = config.head_dim
        cos = torch.randn(batch_size, seq_len, head_dim)
        sin = torch.randn(batch_size, seq_len, head_dim)
        position_embeddings = (cos, sin)
        
        output, _ = attention(hidden_states, position_embeddings)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_attention_gqa_groups(self):
        """Test GQA with different number of kv heads."""
        config = LlamaConfig(
            hidden_size=128,
            num_attention_heads=8,
            num_key_value_heads=2,  # 4:1 ratio
            head_dim=16,
        )
        attention = LlamaAttention(config, layer_idx=0)
        
        assert attention.num_key_value_groups == 4  # 8 // 2

    def test_attention_no_cache(self):
        """Test attention without past_key_value."""
        config = LlamaConfig(
            hidden_size=128,
            num_attention_heads=4,
            head_dim=32,
        )
        attention = LlamaAttention(config, layer_idx=0)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        cos = torch.randn(batch_size, seq_len, config.head_dim)
        sin = torch.randn(batch_size, seq_len, config.head_dim)
        position_embeddings = (cos, sin)
        
        output, present_key_value = attention(
            hidden_states, 
            position_embeddings,
            use_cache=False
        )
        
        assert present_key_value is None

    def test_attention_with_cache(self):
        """Test attention with use_cache=True."""
        config = LlamaConfig(
            hidden_size=128,
            num_attention_heads=4,
            head_dim=32,
        )
        attention = LlamaAttention(config, layer_idx=0)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        cos = torch.randn(batch_size, seq_len, config.head_dim)
        sin = torch.randn(batch_size, seq_len, config.head_dim)
        position_embeddings = (cos, sin)
        
        output, present_key_value = attention(
            hidden_states,
            position_embeddings,
            use_cache=True
        )
        
        assert present_key_value is not None
        assert len(present_key_value) == 2  # key and value


@pytest.mark.pytorch
class TestLlamaMLP:
    """Test cases for LlamaMLP (SwiGLU)."""

    def test_mlp_output_shape(self):
        """Test MLP produces correct output shape."""
        config = LlamaConfig(
            hidden_size=256,
            intermediate_size=512,
        )
        mlp = LlamaMLP(config)
        
        batch_size, seq_len = 2, 10
        x = torch.randn(batch_size, seq_len, config.hidden_size)
        output = mlp(x)
        
        assert output.shape == x.shape

    def test_mlp_swiglu_structure(self):
        """Test MLP has correct SwiGLU structure."""
        config = LlamaConfig(
            hidden_size=256,
            intermediate_size=512,
        )
        mlp = LlamaMLP(config)
        
        assert mlp.gate_proj.out_features == config.intermediate_size
        assert mlp.up_proj.out_features == config.intermediate_size
        assert mlp.down_proj.in_features == config.intermediate_size
        assert mlp.down_proj.out_features == config.hidden_size


@pytest.mark.pytorch
class TestLlamaDecoderLayer:
    """Test cases for LlamaDecoderLayer."""

    def _create_position_embeddings(self, config, batch_size, seq_len, device='cpu'):
        """Helper to create position embeddings for testing."""
        head_dim = config.head_dim
        cos = torch.randn(batch_size, seq_len, head_dim, device=device)
        sin = torch.randn(batch_size, seq_len, head_dim, device=device)
        return (cos, sin)

    def test_decoder_layer_output_shape(self):
        """Test decoder layer produces correct output shape."""
        config = LlamaConfig(
            hidden_size=256,
            num_attention_heads=8,
            head_dim=32,
        )
        layer = LlamaDecoderLayer(config, layer_idx=0)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        position_embeddings = self._create_position_embeddings(config, batch_size, seq_len)
        
        output = layer(hidden_states, position_embeddings=position_embeddings)
        
        assert output.shape == hidden_states.shape

    def test_decoder_layer_with_position_ids(self):
        """Test decoder layer with position_ids."""
        config = LlamaConfig(
            hidden_size=128,
            num_attention_heads=4,
            head_dim=32,
        )
        layer = LlamaDecoderLayer(config, layer_idx=0)
        
        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        position_embeddings = self._create_position_embeddings(config, batch_size, seq_len)
        
        output = layer(hidden_states, position_ids=position_ids, position_embeddings=position_embeddings)
        
        assert output.shape == hidden_states.shape


@pytest.mark.pytorch
class TestLlamaModel:
    """Test cases for full LlamaModel."""

    def test_model_output_shape(self):
        """Test model produces correct output shape."""
        config = LlamaConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            head_dim=32,
            max_position_embeddings=128,
        )
        model = LlamaModel(config)
        
        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids)
        
        assert output.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_with_input_embeds(self):
        """Test model with inputs_embeds instead of input_ids."""
        config = LlamaConfig(
            hidden_size=128,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=32,
        )
        model = LlamaModel(config)
        
        batch_size, seq_len = 2, 10
        inputs_embeds = torch.randn(batch_size, seq_len, config.hidden_size)
        
        output = model(inputs_embeds=inputs_embeds)
        
        assert output.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

    def test_model_hidden_states_output(self):
        """Test model can output hidden states."""
        config = LlamaConfig(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            head_dim=32,
        )
        model = LlamaModel(config)
        
        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids, output_hidden_states=True)
        
        assert output.hidden_states is not None
        assert len(output.hidden_states) == config.num_hidden_layers + 1  # +1 for embedding

    def test_model_forward_consistency(self):
        """Test model forward pass produces consistent results."""
        config = LlamaConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=16,
            vocab_size=100,
        )
        model = LlamaModel(config)
        model.eval()
        
        batch_size, seq_len = 1, 5
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        # Run twice with same input
        with torch.no_grad():
            output1 = model(input_ids)
            output2 = model(input_ids)
        
        assert torch.allclose(output1.last_hidden_state, output2.last_hidden_state)

    def test_model_gradient_flow(self):
        """Test model gradients flow correctly."""
        config = LlamaConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            head_dim=16,
            vocab_size=100,
        )
        model = LlamaModel(config)
        
        batch_size, seq_len = 2, 5
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        output = model(input_ids)
        loss = output.last_hidden_state.mean()
        loss.backward()
        
        # Check that some parameters have gradients
        has_grad = any(p.grad is not None for p in model.parameters())
        assert has_grad


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
