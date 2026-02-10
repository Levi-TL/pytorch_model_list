# Copyright 2025 The ZhipuAI Inc. team and HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for utils.py."""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.utils import (
    PreTrainedConfig,
    RopeParameters,
    ModelOutput,
    BaseModelOutputWithPast,
    Cache,
    DynamicCache,
    rotate_half,
    gelu,
    silu,
    relu,
    selu,
    ACT2FN,
    eager_attention_forward,
    create_causal_mask,
)


class TestPreTrainedConfig:
    """Test cases for PreTrainedConfig."""

    def test_default_initialization(self):
        """Test default initialization."""
        config = PreTrainedConfig()
        assert config.tie_word_embeddings is False

    def test_custom_initialization(self):
        """Test custom initialization with kwargs."""
        config = PreTrainedConfig(
            hidden_size=4096,
            num_layers=40,
            vocab_size=151552,
        )
        assert config.hidden_size == 4096
        assert config.num_layers == 40
        assert config.vocab_size == 151552

    def test_save_pretrained(self, tmp_path):
        """Test saving configuration to file."""
        config = PreTrainedConfig(
            hidden_size=2048,
            num_layers=20,
        )
        config.save_pretrained(str(tmp_path))
        
        assert (tmp_path / "config.json").exists()
        
        with open(tmp_path / "config.json", "r") as f:
            saved_config = f.read()
        
        assert "hidden_size" in saved_config
        assert "2048" in saved_config

    def test_from_pretrained(self, tmp_path):
        """Test loading configuration from file."""
        config = PreTrainedConfig(hidden_size=3072, num_layers=24)
        config.save_pretrained(str(tmp_path))
        
        loaded_config = PreTrainedConfig.from_pretrained(str(tmp_path))
        assert loaded_config.hidden_size == 3072
        assert loaded_config.num_layers == 24

    def test_tie_word_embeddings_default(self):
        """Test tie_word_embeddings default value."""
        config = PreTrainedConfig()
        assert config.tie_word_embeddings is False


class TestRopeParameters:
    """Test cases for RopeParameters."""

    def test_initialization(self):
        """Test basic initialization."""
        rope_params = RopeParameters(
            rope_theta=10000.0,
            partial_rotary_factor=0.5,
        )
        assert rope_params.rope_theta == 10000.0
        assert rope_params.partial_rotary_factor == 0.5

    def test_getitem(self):
        """Test dictionary-like access."""
        rope_params = RopeParameters(rope_theta=5000.0, max_position_embeddings=4096)
        assert rope_params["rope_theta"] == 5000.0
        assert rope_params["max_position_embeddings"] == 4096

    def test_get_with_default(self):
        """Test get method with default value."""
        rope_params = RopeParameters(rope_theta=10000.0)
        assert rope_params.get("nonexistent", 0) == 0
        assert rope_params.get("rope_theta") == 10000.0

    def test_to_dict(self):
        """Test conversion to dictionary."""
        rope_params = RopeParameters(rope_theta=10000.0, factor=1.0)
        params_dict = rope_params.to_dict()
        
        assert isinstance(params_dict, dict)
        assert params_dict["rope_theta"] == 10000.0
        assert params_dict["factor"] == 1.0


class TestCache:
    """Test cases for Cache class."""

    def test_empty_cache(self):
        """Test empty cache initialization."""
        cache = Cache()
        assert len(cache.key_cache) == 0
        assert len(cache.value_cache) == 0

    def test_update_cache(self):
        """Test updating cache."""
        cache = Cache()
        
        key_states = torch.randn(2, 4, 8, 64)
        value_states = torch.randn(2, 4, 8, 64)
        
        cache.update(key_states, value_states, layer_idx=0)
        
        assert len(cache.key_cache) == 1
        assert len(cache.value_cache) == 1
        assert cache.key_cache[0].shape == key_states.shape

    def test_update_multiple_layers(self):
        """Test updating cache for multiple layers."""
        cache = Cache()
        
        for layer_idx in range(3):
            key_states = torch.randn(2, 4, 8, 64)
            value_states = torch.randn(2, 4, 8, 64)
            cache.update(key_states, value_states, layer_idx)
        
        assert len(cache.key_cache) == 3
        assert len(cache.value_cache) == 3

    def test_replace_cache(self):
        """Test replacing existing cache entry."""
        cache = Cache()
        
        key_states1 = torch.randn(2, 4, 8, 64)
        value_states1 = torch.randn(2, 4, 8, 64)
        cache.update(key_states1, value_states1, layer_idx=0)
        
        key_states2 = torch.randn(2, 4, 16, 64)
        value_states2 = torch.randn(2, 4, 16, 64)
        cache.update(key_states2, value_states2, layer_idx=0)
        
        assert cache.key_cache[0].shape == key_states2.shape

    def test_get_seq_length_empty(self):
        """Test getting sequence length from empty cache."""
        cache = Cache()
        assert cache.get_seq_length() == 0

    def test_get_seq_length(self):
        """Test getting sequence length."""
        cache = Cache()
        
        key_states = torch.randn(2, 4, 16, 64)
        value_states = torch.randn(2, 4, 16, 64)
        cache.update(key_states, value_states, layer_idx=0)
        
        assert cache.get_seq_length() == 16


class TestDynamicCache:
    """Test cases for DynamicCache class."""

    def test_inheritance(self):
        """Test that DynamicCache inherits from Cache."""
        cache = DynamicCache()
        assert isinstance(cache, Cache)


class TestActivationFunctions:
    """Test cases for activation functions."""

    def test_gelu_shape(self):
        """Test GELU activation shape preservation."""
        x = torch.randn(4, 256)
        output = gelu(x)
        assert output.shape == x.shape

    def test_gelu_values(self):
        """Test GELU activation values."""
        x = torch.zeros(1, 10)
        output = gelu(x)
        assert not torch.isnan(output).any()

    def test_silu_shape(self):
        """Test SiLU activation shape preservation."""
        x = torch.randn(4, 256)
        output = silu(x)
        assert output.shape == x.shape

    def test_silu_values(self):
        """Test SiLU activation values."""
        x = torch.ones(1, 10)
        output = silu(x)
        assert (output > 0).all()

    def test_relu_shape(self):
        """Test ReLU activation shape preservation."""
        x = torch.randn(4, 256)
        output = relu(x)
        assert output.shape == x.shape

    def test_relu_values(self):
        """Test ReLU activation zeros for negative input."""
        x = torch.tensor([[1.0, -1.0], [-2.0, 2.0]])
        output = relu(x)
        expected = torch.tensor([[1.0, 0.0], [0.0, 2.0]])
        assert torch.allclose(output, expected)

    def test_selu_shape(self):
        """Test SELU activation shape preservation."""
        x = torch.randn(4, 256)
        output = selu(x)
        assert output.shape == x.shape

    def test_act2fn_dict(self):
        """Test ACT2FN dictionary contains expected keys."""
        expected_keys = ["gelu", "relu", "silu", "selu", "gelu_new"]
        for key in expected_keys:
            assert key in ACT2FN


class TestRotateHalf:
    """Test cases for rotate_half function."""

    def test_rotate_half_even_dim(self):
        """Test rotate_half with even hidden dimension."""
        x = torch.randn(2, 4, 8, 64)
        output = rotate_half(x)
        assert output.shape == x.shape

    def test_rotate_half_odd_dim(self):
        """Test rotate_half with odd hidden dimension."""
        x = torch.randn(2, 4, 8, 63)
        output = rotate_half(x)
        assert output.shape == x.shape

    def test_rotate_half_property(self):
        """Test rotate_half preserves norm approximately."""
        x = torch.randn(2, 4, 8, 128)
        x_rotated = rotate_half(x)
        norm_original = torch.linalg.norm(x, dim=-1)
        norm_rotated = torch.linalg.norm(x_rotated, dim=-1)
        assert torch.allclose(norm_original, norm_rotated, rtol=1e-5)


class TestEagerAttentionForward:
    """Test cases for eager_attention_forward function."""

    def test_attention_shape(self):
        """Test attention output shape."""
        class MockModule:
            training = False
        
        module = MockModule()
        query = torch.randn(2, 4, 8, 64)
        key = torch.randn(2, 4, 8, 64)
        value = torch.randn(2, 4, 8, 64)
        
        output, attn_weights = eager_attention_forward(
            module, query, key, value,
        )
        
        assert output.shape == query.shape
        assert attn_weights.shape == (2, 4, 8, 8)

    def test_attention_with_mask(self):
        """Test attention with attention mask."""
        class MockModule:
            training = False
        
        module = MockModule()
        query = torch.randn(2, 4, 8, 64)
        key = torch.randn(2, 4, 8, 64)
        value = torch.randn(2, 4, 8, 64)
        mask = torch.zeros(2, 4, 8, 8)
        
        output, attn_weights = eager_attention_forward(
            module, query, key, value,
            attention_mask=mask,
        )
        
        assert output.shape == query.shape
        assert not torch.isnan(output).any()

    def test_attention_scores_normalized(self):
        """Test that attention weights are normalized."""
        class MockModule:
            training = False
        
        module = MockModule()
        query = torch.randn(2, 4, 8, 64)
        key = torch.randn(2, 4, 8, 64)
        value = torch.randn(2, 4, 8, 64)
        
        output, attn_weights = eager_attention_forward(
            module, query, key, value,
        )
        
        attn_sum = attn_weights.sum(dim=-1)
        assert torch.allclose(attn_sum, torch.ones_like(attn_sum), atol=1e-5)


class TestCreateCausalMask:
    """Test cases for create_causal_mask function."""

    def test_causal_mask_shape(self):
        """Test causal mask shape."""
        config = torch.nn.Linear(10, 10)
        input_embeds = torch.randn(2, 8, 768)
        
        mask = create_causal_mask(
            config=config,
            input_embeds=input_embeds,
        )
        
        assert mask.shape == (1, 1, 8, 8)

    def test_causal_mask_properties(self):
        """Test causal mask has correct properties."""
        seq_len = 10
        input_embeds = torch.randn(2, seq_len, 768)
        
        mask = create_causal_mask(input_embeds=input_embeds)
        
        assert mask[0, 0, 0, 0] == 0  # First position can attend to itself
        assert mask[0, 0, -1, 0] < 0  # Last position cannot attend to earlier positions

    def test_causal_mask_with_none_input(self):
        """Test causal mask with None input_embeds."""
        mask = create_causal_mask(input_embeds=None)
        assert mask is None
