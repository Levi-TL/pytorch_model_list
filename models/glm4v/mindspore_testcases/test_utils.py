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

"""Tests for utils.py (MindSpore version)."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mindspore_code.utils import (
        PreTrainedConfig,
        RopeParameters,
        Cache,
        DynamicCache,
        ModelOutput,
        BaseModelOutputWithPast,
        gelu,
        silu,
        relu,
        selu,
        ACT2FN,
        eager_attention_forward,
        rotate_half,
    )
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE = False


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestPreTrainedConfig:
    """Test cases for PreTrainedConfig (MindSpore)."""

    def test_default_initialization(self):
        """Test default initialization."""
        config = PreTrainedConfig()
        assert config.tie_word_embeddings is False

    def test_kwargs_initialization(self):
        """Test initialization with kwargs."""
        config = PreTrainedConfig(
            hidden_size=768,
            num_layers=12,
            attention_heads=8,
        )
        assert config.hidden_size == 768
        assert config.num_layers == 12
        assert config.attention_heads == 8

    def test_save_and_load_pretrained(self, tmp_path):
        """Test save and load functionality."""
        config = PreTrainedConfig(hidden_size=512, num_layers=6)
        config.save_pretrained(str(tmp_path))
        
        loaded_config = PreTrainedConfig.from_pretrained(str(tmp_path))
        assert loaded_config.hidden_size == 512
        assert loaded_config.num_layers == 6


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestRopeParameters:
    """Test cases for RopeParameters (MindSpore)."""

    def test_initialization(self):
        """Test basic initialization."""
        rope_params = RopeParameters(
            rope_theta=10000.0,
            mrope_section=[16, 24, 24],
            partial_rotary_factor=0.5,
        )
        assert rope_params.rope_theta == 10000.0
        assert rope_params.mrope_section == [16, 24, 24]

    def test_getitem(self):
        """Test dictionary-like access."""
        rope_params = RopeParameters(rope_theta=50000.0)
        assert rope_params["rope_theta"] == 50000.0

    def test_setitem(self):
        """Test dictionary-like assignment."""
        rope_params = RopeParameters()
        rope_params["new_param"] = 100
        assert rope_params.new_param == 100

    def test_get(self):
        """Test get method with default."""
        rope_params = RopeParameters()
        assert rope_params.get("missing", 0) == 0
        assert rope_params.get("existing", 0) is None

    def test_to_dict(self):
        """Test conversion to dictionary."""
        rope_params = RopeParameters(rope_theta=10000.0)
        params_dict = rope_params.to_dict()
        assert "rope_theta" in params_dict


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestCache:
    """Test cases for Cache class (MindSpore)."""

    def test_empty_cache(self):
        """Test empty cache initialization."""
        cache = Cache()
        assert len(cache.key_cache) == 0
        assert len(cache.value_cache) == 0

    def test_update_cache(self):
        """Test updating cache."""
        import mindspore as ms
        
        cache = Cache()
        
        key_states = ms.randn(2, 4, 8, 64)
        value_states = ms.randn(2, 4, 8, 64)
        
        cache.update(key_states, value_states, layer_idx=0, cache_kwargs={})
        
        assert len(cache.key_cache) == 1
        assert len(cache.value_cache) == 1

    def test_get_seq_length(self):
        """Test getting sequence length."""
        import mindspore as ms
        
        cache = Cache()
        assert cache.get_seq_length() == 0
        
        key_states = ms.randn(2, 4, 16, 64)
        value_states = ms.randn(2, 4, 16, 64)
        cache.update(key_states, value_states, layer_idx=0, cache_kwargs={})
        
        assert cache.get_seq_length() == 16


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestDynamicCache:
    """Test cases for DynamicCache class (MindSpore)."""

    def test_initialization(self):
        """Test initialization."""
        cache = DynamicCache()
        assert len(cache.key_cache) == 0

    def test_with_config(self):
        """Test initialization with config."""
        config = PreTrainedConfig(hidden_size=4096)
        cache = DynamicCache(config)
        assert len(cache.key_cache) == 0


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestActivationFunctions:
    """Test cases for activation functions (MindSpore)."""

    def test_gelu_shape(self):
        """Test GELU activation shape preservation."""
        import mindspore as ms
        
        x = ms.randn(4, 256)
        output = gelu(x)
        assert output.shape == x.shape

    def test_silu_shape(self):
        """Test SiLU activation shape preservation."""
        import mindspore as ms
        
        x = ms.randn(4, 256)
        output = silu(x)
        assert output.shape == x.shape

    def test_relu_shape(self):
        """Test ReLU activation shape preservation."""
        import mindspore as ms
        
        x = ms.randn(4, 256)
        output = relu(x)
        assert output.shape == x.shape

    def test_selu_shape(self):
        """Test SeLU activation shape preservation."""
        import mindspore as ms
        
        x = ms.randn(4, 256)
        output = selu(x)
        assert output.shape == x.shape

    def test_act2fn_keys(self):
        """Test ACT2FN dictionary contains expected keys."""
        expected_keys = ["gelu", "relu", "silu", "selu", "gelu_new"]
        for key in expected_keys:
            assert key in ACT2FN


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestRotateHalf:
    """Test cases for rotate_half function (MindSpore)."""

    def test_rotate_half_shape_preservation(self):
        """Test that rotate_half preserves tensor shape."""
        import mindspore as ms
        
        x = ms.randn(2, 4, 8, 64)
        output = rotate_half(x)
        assert output.shape == x.shape

    def test_rotate_half_different_sizes(self):
        """Test rotate_half with various tensor sizes."""
        import mindspore as ms
        
        test_cases = [
            (1, 1, 1, 32),
            (2, 4, 16, 128),
            (8, 12, 32, 256),
        ]
        
        for batch, heads, seq_len, hidden_dim in test_cases:
            x = ms.randn(batch, heads, seq_len, hidden_dim)
            output = rotate_half(x)
            assert output.shape == x.shape
