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

"""Tests for modular_glm4v.py (MindSpore version)."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mindspore_code.modular_glm4v import (
        rotate_half,
        rotate_half_llm,
        apply_multimodal_rotary_pos_emb,
        Glm4RotaryEmbedding,
        Glm4MLP,
        Glm4RMSNorm,
        Glm4vRMSNorm,
        Glm4VisionMlp,
        Glm4vVisionPatchEmbed,
        Glm4vVisionRotaryEmbedding,
        Glm4vVisionPatchMerger,
    )
    from mindspore_code.configuration_glm4v import Glm4vVisionConfig, Glm4vTextConfig
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE = False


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


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestRotateHalfLLM:
    """Test cases for rotate_half_llm function (MindSpore)."""

    def test_rotate_half_llm_shape(self):
        """Test rotate_half_llm shape preservation."""
        import mindspore as ms
        
        x = ms.randn(2, 4, 8, 64)
        output = rotate_half_llm(x)
        assert output.shape == x.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestApplyMultimodalRotaryPosEmb:
    """Test cases for apply_multimodal_rotary_pos_emb function (MindSpore)."""

    def test_output_shapes(self):
        """Test that output shapes match input shapes."""
        import mindspore as ms
        import mindspore.mint as mint
        
        batch_size, num_heads, seq_len, head_dim = 2, 8, 16, 64
        mrope_section = [16, 24, 24]
        
        q = ms.randn(batch_size, num_heads, seq_len, head_dim)
        k = ms.randn(batch_size, num_heads, seq_len, head_dim)
        cos = ms.randn(1, seq_len, sum(mrope_section))
        sin = ms.randn(1, seq_len, sum(mrope_section))
        
        q_embed, k_embed = apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section)
        
        assert q_embed.shape == q.shape
        assert k_embed.shape == k.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4RotaryEmbedding:
    """Test cases for Glm4RotaryEmbedding (MindSpore)."""

    def test_initialization(self):
        """Test initialization with text config."""
        config = Glm4vTextConfig(
            hidden_size=4096,
            num_attention_heads=32,
            rope_theta=10000.0,
        )
        embedding = Glm4RotaryEmbedding(config)
        
        assert embedding.hidden_size == 4096
        assert embedding.num_heads == 32

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        config = Glm4vTextConfig(
            hidden_size=4096,
            num_attention_heads=32,
            rope_theta=10000.0,
        )
        embedding = Glm4RotaryEmbedding(config)
        
        batch_size, seq_len = 2, 128
        position_ids = ms.randint(0, seq_len, (batch_size, seq_len))
        hidden_states = ms.randn(batch_size, seq_len, 4096)
        
        cos, sin = embedding(hidden_states, position_ids)
        
        assert cos.shape == (batch_size, seq_len, 128)
        assert sin.shape == (batch_size, seq_len, 128)


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4MLP:
    """Test cases for Glm4MLP (MindSpore)."""

    def test_initialization(self):
        """Test initialization with text config."""
        config = Glm4vTextConfig(
            hidden_size=4096,
            intermediate_size=13696,
            hidden_act="silu",
        )
        mlp = Glm4MLP(config, bias=False)
        
        assert mlp.hidden_size == 4096
        assert mlp.intermediate_size == 13696

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        config = Glm4vTextConfig(
            hidden_size=4096,
            intermediate_size=13696,
            hidden_act="silu",
        )
        mlp = Glm4MLP(config, bias=False)
        
        batch_size, seq_len = 2, 128
        hidden_states = ms.randn(batch_size, seq_len, 4096)
        
        output = mlp(hidden_states)
        
        assert output.shape == hidden_states.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4RMSNorm:
    """Test cases for Glm4RMSNorm (MindSpore)."""

    def test_initialization(self):
        """Test initialization."""
        norm = Glm4RMSNorm(hidden_size=4096, eps=1e-6)
        
        assert norm.hidden_size == 4096
        assert norm.eps == 1e-6

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        norm = Glm4RMSNorm(hidden_size=4096, eps=1e-6)
        
        batch_size, seq_len = 2, 128
        hidden_states = ms.randn(batch_size, seq_len, 4096)
        
        output = norm(hidden_states)
        
        assert output.shape == hidden_states.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vRMSNorm:
    """Test cases for Glm4vRMSNorm (MindSpore)."""

    def test_initialization(self):
        """Test initialization."""
        norm = Glm4vRMSNorm(hidden_size=1536, eps=1e-5)
        
        assert norm.hidden_size == 1536

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        norm = Glm4vRMSNorm(hidden_size=1536, eps=1e-5)
        
        batch_size, seq_len = 2, 256
        hidden_states = ms.randn(batch_size, seq_len, 1536)
        
        output = norm(hidden_states)
        
        assert output.shape == hidden_states.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4VisionMlp:
    """Test cases for Glm4VisionMlp (MindSpore)."""

    def test_initialization(self):
        """Test initialization with vision config."""
        config = Glm4vVisionConfig(
            hidden_size=1536,
            intermediate_size=13696,
            out_hidden_size=4096,
            hidden_act="silu",
        )
        mlp = Glm4VisionMlp(config, bias=False)
        
        assert mlp.hidden_size == 1536
        assert mlp.out_hidden_size == 4096

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        config = Glm4vVisionConfig(
            hidden_size=1536,
            intermediate_size=13696,
            out_hidden_size=4096,
            hidden_act="silu",
        )
        mlp = Glm4VisionMlp(config, bias=False)
        
        batch_size, seq_len = 2, 576
        hidden_states = ms.randn(batch_size, seq_len, 1536)
        
        output = mlp(hidden_states)
        
        assert output.shape == hidden_states.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vVisionPatchEmbed:
    """Test cases for Glm4vVisionPatchEmbed (MindSpore)."""

    def test_initialization(self):
        """Test initialization with vision config."""
        config = Glm4vVisionConfig(
            in_channels=3,
            hidden_size=1536,
            patch_size=14,
            image_size=336,
        )
        patch_embed = Glm4vVisionPatchEmbed(config)
        
        assert patch_embed.embed_dim == 1536
        assert patch_embed.patch_size == 14

    def test_forward(self):
        """Test forward pass with 4D input."""
        import mindspore as ms
        
        config = Glm4vVisionConfig(
            in_channels=3,
            hidden_size=1536,
            patch_size=14,
            image_size=336,
        )
        patch_embed = Glm4vVisionPatchEmbed(config)
        
        batch_size = 2
        images = ms.randn(batch_size, 3, 336, 336)
        
        output = patch_embed(images)
        
        num_patches = (336 // 14) ** 2
        assert output.shape == (batch_size, num_patches, 1536)


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vVisionRotaryEmbedding:
    """Test cases for Glm4vVisionRotaryEmbedding (MindSpore)."""

    def test_initialization(self):
        """Test initialization."""
        embedding = Glm4vVisionRotaryEmbedding(dim=64)
        
        assert embedding.dim == 64

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        embedding = Glm4vVisionRotaryEmbedding(dim=64)
        
        max_seq_len = 256
        emb = embedding(max_seq_len)
        
        assert emb.shape == (max_seq_len, 128)


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vVisionPatchMerger:
    """Test cases for Glm4vVisionPatchMerger (MindSpore)."""

    def test_initialization(self):
        """Test initialization."""
        merger = Glm4vVisionPatchMerger(
            dim=1536,
            context_dim=4096,
            hidden_act="silu",
            bias=False,
        )
        
        assert merger.proj.out_channels == 1536

    def test_forward(self):
        """Test forward pass."""
        import mindspore as ms
        
        merger = Glm4vVisionPatchMerger(
            dim=1536,
            context_dim=4096,
            hidden_act="silu",
            bias=False,
        )
        
        batch_size, seq_len = 2, 576
        hidden_state = ms.randn(batch_size, seq_len, 1536)
        
        output = merger(hidden_state)
        
        assert output.shape == hidden_state.shape


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestIntegration:
    """Integration tests for MindSpore modular components."""

    def test_config_and_modules(self):
        """Test that config can be used with modules."""
        import mindspore as ms
        
        text_config = Glm4vTextConfig(
            hidden_size=4096,
            intermediate_size=13696,
            num_attention_heads=32,
            hidden_act="silu",
        )
        
        mlp = Glm4MLP(text_config, bias=False)
        norm = Glm4RMSNorm(hidden_size=4096, eps=1e-5)
        
        hidden_states = ms.randn(2, 128, 4096)
        
        normed = norm(hidden_states)
        output = mlp(normed)
        
        assert output.shape == hidden_states.shape

    def test_vision_config_and_modules(self):
        """Test that vision config can be used with vision modules."""
        import mindspore as ms
        
        vision_config = Glm4vVisionConfig(
            hidden_size=1536,
            intermediate_size=13696,
            out_hidden_size=4096,
            patch_size=14,
            image_size=336,
        )
        
        patch_embed = Glm4vVisionPatchEmbed(vision_config)
        mlp = Glm4VisionMlp(vision_config, bias=False)
        
        images = ms.randn(2, 3, 336, 336)
        
        patches = patch_embed(images)
        output = mlp(patches)
        
        assert output.shape == patches.shape
