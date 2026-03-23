"""Tests for MindSpore LLaMA configuration."""

import sys
import os

# Add mindspore_code to path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, mindspore_path)

import pytest
from configuration_llama import LlamaConfig


@pytest.mark.mindspore
class TestLlamaMindSporeConfig:
    """Test cases for MindSpore LlamaConfig."""

    def test_default_config(self):
        """Test default configuration values."""
        config = LlamaConfig()
        
        assert config.vocab_size == 32000
        assert config.hidden_size == 4096
        assert config.intermediate_size == 11008
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 32
        assert config.hidden_act == "silu"
        assert config.max_position_embeddings == 2048
        assert config.initializer_range == 0.02
        assert config.rms_norm_eps == 1e-6
        assert config.use_cache is True
        assert config.bos_token_id == 1
        assert config.eos_token_id == 2
        assert config.tie_word_embeddings is False
        assert config.attention_bias is False
        assert config.attention_dropout == 0.0
        assert config.mlp_bias is False

    def test_head_dim_calculation(self):
        """Test head_dim is calculated correctly."""
        config = LlamaConfig()
        expected_head_dim = config.hidden_size // config.num_attention_heads
        assert config.head_dim == expected_head_dim

    def test_custom_head_dim(self):
        """Test custom head_dim override."""
        config = LlamaConfig(head_dim=128)
        assert config.head_dim == 128

    def test_gqa_config(self):
        """Test Grouped Query Attention configuration."""
        config = LlamaConfig(
            num_attention_heads=32,
            num_key_value_heads=8,
        )
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 8

    def test_mqa_config(self):
        """Test Multi Query Attention configuration (GQA with 1 kv head)."""
        config = LlamaConfig(
            num_attention_heads=32,
            num_key_value_heads=1,
        )
        assert config.num_key_value_heads == 1

    def test_mha_config(self):
        """Test Multi Head Attention configuration (equal heads)."""
        config = LlamaConfig(
            num_attention_heads=16,
            num_key_value_heads=None,  # Should default to num_attention_heads
        )
        assert config.num_key_value_heads == 16

    def test_config_to_dict(self):
        """Test config serialization to dict."""
        config = LlamaConfig(vocab_size=50000, hidden_size=2048)
        config_dict = config.to_dict()
        
        assert config_dict["vocab_size"] == 50000
        assert config_dict["hidden_size"] == 2048

    def test_rope_theta(self):
        """Test RoPE theta parameter."""
        config = LlamaConfig(rope_theta=500000.0)
        assert config.rope_theta == 500000.0

    def test_bias_config(self):
        """Test bias configurations."""
        config = LlamaConfig(
            attention_bias=True,
            mlp_bias=True,
        )
        assert config.attention_bias is True
        assert config.mlp_bias is True

    def test_pad_token_id(self):
        """Test padding token id."""
        config = LlamaConfig(pad_token_id=0)
        assert config.pad_token_id == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
