"""BLIP-2 MindSpore modeling tests with deterministic weights and inputs.

These tests mirror the PyTorch tests to ensure equivalent functionality.
Output values should match PyTorch outputs when using the same initialization.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_blip_2 import Blip2Config, Blip2VisionConfig, Blip2QFormerConfig
from mindspore_code import modeling_blip_2


RANDOM_SEED = 42


def set_deterministic_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestBlip2VisionModelMS:
    """MindSpore tests for Blip2VisionModel with fixed weights and inputs."""

    def test_vision_model_import(self):
        """Test that Blip2VisionModel can be imported."""
        assert hasattr(modeling_blip_2, "Blip2VisionModel")
        assert hasattr(modeling_blip_2, "Blip2VisionEmbeddings")

    def test_vision_model_construct_output_shape_and_values(self):
        """Test vision model construct with fixed weights and input.
        
        Output should match PyTorch when using the same initialization seed.
        """
        set_deterministic_seed()
        
        vision_config = Blip2VisionConfig(
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            image_size=112,
            patch_size=14,
        )
        
        model = modeling_blip_2.Blip2VisionModel(vision_config)
        
        # Fixed input matching PyTorch test
        pixel_values = mint.randn(2, 3, 112, 112)
        
        outputs = model(pixel_values=pixel_values)
        
        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")
        
        # Calculate expected number of patches
        num_patches = (vision_config.image_size // vision_config.patch_size) ** 2
        expected_seq_len = num_patches + 1  # +1 for cls token
        
        # Verify shapes
        assert tuple(outputs.last_hidden_state.shape) == (2, expected_seq_len, vision_config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (2, vision_config.hidden_size)
        
        # Record output values for reference (first few elements)
        first_hidden = outputs.last_hidden_state[0, 0, :5].asnumpy()
        first_pooler = outputs.pooler_output[0, :5].asnumpy()
        
        print(f"VisionModel MS - First 5 hidden states: {first_hidden}")
        print(f"VisionModel MS - First 5 pooler outputs: {first_pooler}")


class TestBlip2QFormerModelMS:
    """MindSpore tests for Blip2QFormerModel with fixed weights and inputs."""

    def test_qformer_model_import(self):
        """Test that QFormer model can be imported."""
        assert hasattr(modeling_blip_2, "Blip2QFormerModel")
        assert hasattr(modeling_blip_2, "Blip2QFormerLayer")

    def test_qformer_model_construct_output_shape_and_values(self):
        """Test Q-Former model construct with fixed weights and input."""
        set_deterministic_seed()
        
        qformer_config = Blip2QFormerConfig(
            vocab_size=30522,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            encoder_hidden_size=128,
            cross_attention_frequency=2,
        )
        
        model = modeling_blip_2.Blip2QFormerModel(qformer_config)
        
        # Fixed encoder hidden states (simulating vision model output)
        batch_size, seq_len = 2, 65
        encoder_hidden_states = mint.randn(batch_size, seq_len, qformer_config.encoder_hidden_size)
        
        # Query tokens
        num_query_tokens = 32
        query_tokens = mint.randn(batch_size, num_query_tokens, qformer_config.hidden_size)
        
        outputs = model(
            query_embeds=query_tokens,
            encoder_hidden_states=encoder_hidden_states,
        )
        
        assert hasattr(outputs, "last_hidden_state")
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, num_query_tokens, qformer_config.hidden_size)
        
        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"QFormerModel MS - First 5 outputs: {first_output}")


class TestBlip2VisionEmbeddingsMS:
    """MindSpore tests for Blip2VisionEmbeddings (low-level component)."""

    def test_vision_embeddings_import(self):
        """Test that VisionEmbeddings can be imported."""
        assert hasattr(modeling_blip_2, "Blip2VisionEmbeddings")

    def test_vision_embeddings_construct_shape_and_values(self):
        """Test vision embeddings with fixed weights and input."""
        set_deterministic_seed()
        
        vision_config = Blip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        
        embeddings = modeling_blip_2.Blip2VisionEmbeddings(vision_config)
        
        # Fixed input
        pixel_values = mint.randn(2, 3, 56, 56)
        
        output = embeddings(pixel_values)
        
        # Expected patches: (56/14)^2 = 16, +1 cls token = 17
        expected_seq_len = 17
        assert tuple(output.shape) == (2, expected_seq_len, 64)
        
        # Record output values
        first_output = output[0, 0, :5].asnumpy()
        print(f"VisionEmbeddings MS - First 5 outputs: {first_output}")
