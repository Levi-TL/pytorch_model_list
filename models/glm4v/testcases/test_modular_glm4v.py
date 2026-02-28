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

"""Tests for modular_glm4v.py."""

import pytest
import torch
import torch.nn as nn
#from torch_npu.contrib import transfer_to_npu
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.modular_glm4v import (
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


class TestRotateHalf:
    """Test cases for rotate_half function."""

    def test_rotate_half_shape_preservation(self):
        """Test that rotate_half preserves tensor shape."""
        x = torch.randn(2, 4, 8, 64)
        output = rotate_half(x)
        assert output.shape == x.shape

    def test_rotate_half_different_sizes(self):
        """Test rotate_half with various tensor sizes."""
        test_cases = [
            (1, 1, 1, 32),
            (2, 4, 16, 128),
            (8, 12, 32, 256),
        ]
        
        for batch, heads, seq_len, hidden_dim in test_cases:
            x = torch.randn(batch, heads, seq_len, hidden_dim)
            output = rotate_half(x)
            assert output.shape == x.shape

    def test_rotate_half_orthogonality(self):
        """Test that rotate_half preserves vector norms."""
        x = torch.randn(2, 4, 8, 128)
        x_rotated = rotate_half(x)
        
        norm_original = torch.linalg.norm(x, dim=-1)
        norm_rotated = torch.linalg.norm(x_rotated, dim=-1)
        
        assert torch.allclose(norm_original, norm_rotated, atol=1e-5)

    def test_rotate_half_odd_dim(self):
        """Test rotate_half with odd hidden dimension."""
        x = torch.randn(2, 4, 8, 63)
        output = rotate_half(x)
        assert output.shape == x.shape


class TestRotateHalfLLM:
    """Test cases for rotate_half_llm function."""

    def test_rotate_half_llm_shape(self):
        """Test rotate_half_llm shape preservation."""
        x = torch.randn(2, 4, 8, 64)
        output = rotate_half_llm(x)
        assert output.shape == x.shape

    def test_rotate_half_llm_equivalence(self):
        """Test that rotate_half_llm produces similar results to rotate_half."""
        x = torch.randn(4, 8, 16, 128)
        output1 = rotate_half(x)
        output2 = rotate_half_llm(x)
        assert torch.allclose(output1, output2)


class TestApplyMultimodalRotaryPosEmb:
    """Test cases for apply_multimodal_rotary_pos_emb function."""

    def test_output_shapes(self):
        """Test that output shapes match input shapes."""
        batch_size, seq_len, hidden_dim = 2, 8, 256
        q = torch.randn(batch_size, seq_len, hidden_dim)
        k = torch.randn(batch_size, seq_len, hidden_dim)
        cos = torch.randn(1, seq_len, hidden_dim // 2)
        sin = torch.randn(1, seq_len, hidden_dim // 2)
        mrope_section = [64, 64, 64]
        
        q_out, k_out = apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section)
        
        assert q_out.shape == q.shape
        assert k_out.shape == k.shape

    def test_with_unsqueeze_dim(self):
        """Test with different unsqueeze_dim values."""
        batch_size, seq_len, hidden_dim = 1, 16, 128
        q = torch.randn(batch_size, seq_len, hidden_dim)
        k = torch.randn(batch_size, seq_len, hidden_dim)
        cos = torch.randn(1, seq_len, hidden_dim // 2)
        sin = torch.randn(1, seq_len, hidden_dim // 2)
        mrope_section = [32, 32, 32]
        
        for unsqueeze_dim in [0, 1, 2, 3]:
            q_out, k_out = apply_multimodal_rotary_pos_emb(
                q, k, cos, sin, mrope_section, unsqueeze_dim=unsqueeze_dim
            )
            assert q_out.shape == q.shape
            assert k_out.shape == k.shape

    def test_different_mrope_sections(self):
        """Test with different mrope_section configurations."""
        batch_size, seq_len = 2, 8
        hidden_dim = 192
        q = torch.randn(batch_size, seq_len, hidden_dim)
        k = torch.randn(batch_size, seq_len, hidden_dim)
        cos = torch.randn(1, seq_len, hidden_dim // 2)
        sin = torch.randn(1, seq_len, hidden_dim // 2)
        
        mrope_configs = [
            [32, 32, 32],
            [64, 64, 64],
            [48, 48, 96],
        ]
        
        for mrope_section in mrope_configs:
            q_out, k_out = apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section)
            assert q_out.shape == q.shape


class TestGlm4RotaryEmbedding:
    """Test cases for Glm4RotaryEmbedding class."""

    def test_initialization(self):
        """Test basic initialization."""
        class MockConfig:
            hidden_size = 4096
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = None
        
        config = MockConfig()
        embedding = Glm4RotaryEmbedding(config)
        
        assert embedding.hidden_size == 4096
        assert embedding.num_heads == 32
        assert embedding.head_dim == 128

    def test_forward_shape(self):
        """Test forward pass output shapes."""
        class MockConfig:
            hidden_size = 2048
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = None
        
        config = MockConfig()
        embedding = Glm4RotaryEmbedding(config)
        
        x = torch.randn(2, 32, 128, 128)
        position_ids = torch.randint(0, 100, (2, 128))
        
        cos, sin = embedding(x, position_ids)
        
        assert cos.shape == x.shape
        assert sin.shape == x.shape

    def test_different_sequence_lengths(self):
        """Test with different sequence lengths."""
        class MockConfig:
            hidden_size = 4096
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = None
        
        config = MockConfig()
        embedding = Glm4RotaryEmbedding(config)
        
        for seq_len in [1, 32, 128, 512]:
            x = torch.randn(2, 32, seq_len, 128)
            position_ids = torch.randint(0, seq_len, (2, seq_len))
            
            cos, sin = embedding(x, position_ids)
            assert cos.shape == x.shape

    def test_rope_scaling_linear(self):
        """Test rope scaling with linear type."""
        class MockConfig:
            hidden_size = 4096
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = {"type": "linear", "factor": 2.0}
        
        config = MockConfig()
        embedding = Glm4RotaryEmbedding(config)
        
        assert embedding.scaling_factor == 2.0

    def test_rope_scaling_dynamic(self):
        """Test rope scaling with dynamic type."""
        class MockConfig:
            hidden_size = 4096
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = {"type": "dynamic"}
        
        config = MockConfig()
        embedding = Glm4RotaryEmbedding(config)
        
        assert embedding.scaling_factor is None

    def test_invalid_rope_scaling(self):
        """Test invalid rope scaling type raises error."""
        class MockConfig:
            hidden_size = 4096
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = {"type": "invalid"}
        
        config = MockConfig()
        
        with pytest.raises(ValueError, match="Unknown rope scaling type"):
            Glm4RotaryEmbedding(config)


class TestGlm4MLP:
    """Test cases for Glm4MLP class."""

    def test_initialization(self):
        """Test basic initialization."""
        class MockConfig:
            hidden_size = 4096
            intermediate_size = 13696
            hidden_act = "silu"
        
        config = MockConfig()
        mlp = Glm4MLP(config)
        
        assert mlp.hidden_size == 4096
        assert mlp.intermediate_size == 13696

    def test_forward_shape(self):
        """Test forward pass output shape."""
        class MockConfig:
            hidden_size = 2048
            intermediate_size = 8192
            hidden_act = "silu"
        
        config = MockConfig()
        mlp = Glm4MLP(config)
        
        x = torch.randn(2, 128, 2048)
        output = mlp(x)
        
        assert output.shape == x.shape

    def test_different_hidden_acts(self):
        """Test with different activation functions."""
        class MockConfig:
            hidden_size = 1024
            intermediate_size = 4096
        
        for act in ["gelu", "relu", "silu"]:
            config = MockConfig()
            config.hidden_act = act
            
            mlp = Glm4MLP(config)
            x = torch.randn(2, 64, 1024)
            output = mlp(x)
            
            assert output.shape == x.shape
            assert not torch.isnan(output).any()

    def test_with_bias(self):
        """Test MLP with bias enabled."""
        class MockConfig:
            hidden_size = 1024
            intermediate_size = 4096
            hidden_act = "silu"
        
        config = MockConfig()
        mlp = Glm4MLP(config, bias=True)
        
        x = torch.randn(2, 64, 1024)
        output = mlp(x)
        
        assert output.shape == x.shape


class TestGlm4RMSNorm:
    """Test cases for Glm4RMSNorm class."""

    def test_initialization(self):
        """Test basic initialization."""
        norm = Glm4RMSNorm(hidden_size=4096, eps=1e-6)
        
        assert norm.hidden_size == 4096
        assert norm.eps == 1e-6
        assert norm.weight.shape == (4096,)

    def test_forward_shape(self):
        """Test forward pass shape preservation."""
        norm = Glm4RMSNorm(hidden_size=2048)
        
        x = torch.randn(2, 128, 2048)
        output = norm(x)
        
        assert output.shape == x.shape

    def test_output_properties(self):
        """Test output has expected properties."""
        norm = Glm4RMSNorm(hidden_size=1024, eps=1e-5)
        
        x = torch.randn(4, 64, 1024)
        output = norm(x)
        
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()

    def test_eps_parameter(self):
        """Test that eps parameter affects computation."""
        norm1 = Glm4RMSNorm(hidden_size=512, eps=1e-12)
        norm2 = Glm4RMSNorm(hidden_size=512, eps=1e-3)
        
        x = torch.randn(1, 32, 512)
        out1 = norm1(x)
        out2 = norm2(x)
        
        assert not torch.allclose(out1, out2)


class TestGlm4vRMSNorm:
    """Test cases for Glm4vRMSNorm class."""

    def test_inheritance(self):
        """Test that Glm4vRMSNorm inherits from Glm4RMSNorm."""
        norm = Glm4vRMSNorm(hidden_size=1024)
        assert isinstance(norm, Glm4RMSNorm)

    def test_functionality(self):
        """Test basic functionality."""
        norm = Glm4vRMSNorm(hidden_size=2048)
        x = torch.randn(2, 64, 2048)
        output = norm(x)
        
        assert output.shape == x.shape
        assert not torch.isnan(output).any()


class TestGlm4VisionMlp:
    """Test cases for Glm4VisionMlp class."""

    def test_initialization(self):
        """Test basic initialization."""
        class MockConfig:
            hidden_size = 1536
            intermediate_size = 13696
            out_hidden_size = 4096
            hidden_act = "gelu"
        
        config = MockConfig()
        mlp = Glm4VisionMlp(config)
        
        assert mlp.hidden_size == 1536
        assert mlp.intermediate_size == 13696
        assert mlp.out_hidden_size == 4096

    def test_forward_shape(self):
        """Test forward pass output shape."""
        class MockConfig:
            hidden_size = 1536
            intermediate_size = 13696
            out_hidden_size = 4096
            hidden_act = "silu"
        
        config = MockConfig()
        mlp = Glm4VisionMlp(config)
        
        x = torch.randn(2, 576, 1536)
        output = mlp(x)
        
        assert output.shape == x.shape


class TestGlm4vVisionPatchEmbed:
    """Test cases for Glm4vVisionPatchEmbed class."""

    def test_initialization(self):
        """Test basic initialization."""
        class MockConfig:
            patch_size = 14
            temporal_patch_size = 2
            in_channels = 3
            hidden_size = 1536
        
        config = MockConfig()
        embed = Glm4vVisionPatchEmbed(config)
        
        assert embed.patch_size == 14
        assert embed.temporal_patch_size == 2
        assert embed.in_channels == 3
        assert embed.embed_dim == 1536

    def test_forward_with_4d_input(self):
        """Test forward pass with 4D input (single frame)."""
        class MockConfig:
            patch_size = 14
            temporal_patch_size = 2
            in_channels = 3
            hidden_size = 1536
        
        config = MockConfig()
        embed = Glm4vVisionPatchEmbed(config)
        
        x = torch.randn(1, 3, 336, 336)
        output = embed(x)
        
        expected_seq_len = (336 // 14) * (336 // 14)
        assert output.shape[1] == expected_seq_len
        assert output.shape[-1] == 1536

    def test_forward_with_5d_input(self):
        """Test forward pass with 5D input (multiple frames)."""
        class MockConfig:
            patch_size = 14
            temporal_patch_size = 2
            in_channels = 3
            hidden_size = 1536
        
        config = MockConfig()
        embed = Glm4vVisionPatchEmbed(config)
        
        num_frames = 4
        x = torch.randn(1, num_frames, 3, 336, 336)
        output = embed(x)
        
        expected_seq_len = num_frames * (336 // 14) * (336 // 14)
        assert output.shape[1] == expected_seq_len
        assert output.shape[-1] == 1536


class TestGlm4vVisionRotaryEmbedding:
    """Test cases for Glm4vVisionRotaryEmbedding class."""

    def test_initialization(self):
        """Test basic initialization."""
        embed = Glm4vVisionRotaryEmbedding(dim=128)
        
        assert embed.dim == 128
        assert embed.theta == 10000.0

    def test_forward_shape(self):
        """Test forward pass output shape."""
        embed = Glm4vVisionRotaryEmbedding(dim=64)
        
        max_seq_len = 256
        output = embed(max_seq_len)
        
        assert output.shape == (max_seq_len, 128)

    def test_different_dimensions(self):
        """Test with different embedding dimensions."""
        for dim in [32, 64, 128, 256]:
            embed = Glm4vVisionRotaryEmbedding(dim=dim)
            max_seq_len = 100
            
            output = embed(max_seq_len)
            assert output.shape == (max_seq_len, dim * 2)

    def test_different_sequence_lengths(self):
        """Test with different sequence lengths."""
        embed = Glm4vVisionRotaryEmbedding(dim=64)
        
        for seq_len in [1, 32, 128, 512]:
            output = embed(seq_len)
            assert output.shape[0] == seq_len


class TestGlm4vVisionPatchMerger:
    """Test cases for Glm4vVisionPatchMerger class."""

    def test_initialization(self):
        """Test basic initialization."""
        merger = Glm4vVisionPatchMerger(
            dim=1024,
            context_dim=4096,
            hidden_act="gelu",
            bias=True
        )
        
        assert merger.proj.in_features == 1024
        assert merger.gate_proj.in_features == 1024
        assert merger.down_proj.out_features == 1024

    def test_forward_shape(self):
        """Test forward pass output shape."""
        merger = Glm4vVisionPatchMerger(
            dim=1024,
            context_dim=4096,
            hidden_act="gelu"
        )
        
        x = torch.randn(2, 576, 1024)
        output = merger(x)
        
        assert output.shape == x.shape

    def test_with_different_hidden_acts(self):
        """Test with different activation functions."""
        for act in ["gelu", "silu", "relu"]:
            merger = Glm4vVisionPatchMerger(
                dim=512,
                context_dim=2048,
                hidden_act=act
            )
            x = torch.randn(1, 100, 512)
            output = merger(x)
            
            assert output.shape == x.shape
            assert not torch.isnan(output).any()


class TestIntegration:
    """Integration tests for modular_glm4v components."""

    def test_rotate_half_in_mlp_context(self):
        """Test rotate_half in the context of MLP processing."""
        x = torch.randn(2, 4, 8, 128)
        
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        rotated = rotate_half(x)
        
        assert rotated.shape == x.shape

    def test_rope_embedding_with_attention(self):
        """Test rope embedding integration with attention-like structure."""
        class MockConfig:
            hidden_size = 2048
            num_attention_heads = 32
            rope_theta = 10000.0
            rope_scaling = None
        
        embedding = Glm4RotaryEmbedding(MockConfig())
        
        batch_size, seq_len = 2, 64
        x = torch.randn(batch_size, 32, seq_len, 64)
        position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        
        cos, sin = embedding(x, position_ids)
        
        assert cos.shape == x.shape
        assert sin.shape == x.shape

    def test_norm_and_mlp_chain(self):
        """Test chaining RMSNorm and MLP."""
        class MockConfig:
            hidden_size = 1024
            intermediate_size = 4096
            hidden_act = "silu"
        
        norm = Glm4RMSNorm(hidden_size=1024)
        mlp = Glm4MLP(MockConfig())
        
        x = torch.randn(2, 64, 1024)
        
        x_norm = norm(x)
        x_mlp = mlp(x_norm)
        
        assert x_mlp.shape == x.shape

    def test_vision_embed_to_merger(self):
        """Test vision patch embed to patch merger chain."""
        class MockConfig:
            patch_size = 14
            temporal_patch_size = 2
            in_channels = 3
            hidden_size = 1536
        
        embed = Glm4vVisionPatchEmbed(MockConfig())
        merger = Glm4vVisionPatchMerger(
            dim=1536,
            context_dim=4096,
            hidden_act="gelu"
        )
        
        x = torch.randn(1, 3, 336, 336)
        embedded = embed(x)
        merged = merger(embedded)
        
        assert merged.shape == embedded.shape
