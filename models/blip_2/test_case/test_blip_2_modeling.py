"""BLIP-2 PyTorch modeling tests with deterministic weights and inputs.

The purpose is to verify that the decoupled PyTorch model produces consistent,
reproducible outputs when given fixed random seeds and fixed input tensors.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.pytorch

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_blip_2 import Blip2Config, Blip2VisionConfig, Blip2QFormerConfig
from decoupling_code import modeling_blip_2


RANDOM_SEED = 42


def set_deterministic_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestBlip2VisionModel:
    """Tests for Blip2VisionModel with fixed weights and inputs."""

    def test_vision_model_import(self):
        """Test that Blip2VisionModel can be imported."""
        assert hasattr(modeling_blip_2, "Blip2VisionModel")
        assert hasattr(modeling_blip_2, "Blip2VisionEmbeddings")

    def test_vision_model_forward_output_shape_and_values(self):
        """Test vision model forward with fixed weights and input.
        
        Expected output values are recorded for reference.
        """
        set_deterministic_seed()
        
        # Small config for fast testing
        vision_config = Blip2VisionConfig(
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            image_size=112,
            patch_size=14,
        )
        
        model = modeling_blip_2.Blip2VisionModel(vision_config)
        model.eval()
        
        # Fixed input: batch_size=2, channels=3, height=112, width=112
        pixel_values = torch.randn(2, 3, 112, 112)
        
        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)
        
        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")
        
        # Calculate expected number of patches
        num_patches = (vision_config.image_size // vision_config.patch_size) ** 2  # 64
        expected_seq_len = num_patches + 1  # +1 for cls token
        
        # Verify shapes
        assert outputs.last_hidden_state.shape == (2, expected_seq_len, vision_config.hidden_size)
        assert outputs.pooler_output.shape == (2, vision_config.hidden_size)
        
        # Record output values for reference (first few elements)
        first_hidden = outputs.last_hidden_state[0, 0, :5].numpy()
        first_pooler = outputs.pooler_output[0, :5].numpy()
        
        print(f"VisionModel - First 5 hidden states: {first_hidden}")
        print(f"VisionModel - First 5 pooler outputs: {first_pooler}")


class TestBlip2QFormerModel:
    """Tests for Blip2QFormerModel with fixed weights and inputs."""

    def test_qformer_model_import(self):
        """Test that QFormer model can be imported."""
        assert hasattr(modeling_blip_2, "Blip2QFormerModel")
        assert hasattr(modeling_blip_2, "Blip2QFormerLayer")

    def test_qformer_model_forward_output_shape_and_values(self):
        """Test Q-Former model forward with fixed weights and input."""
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
        model.eval()
        
        # Fixed encoder hidden states (simulating vision model output)
        batch_size, seq_len = 2, 65
        encoder_hidden_states = torch.randn(batch_size, seq_len, qformer_config.encoder_hidden_size)
        
        # Query tokens
        num_query_tokens = 32
        query_tokens = torch.randn(batch_size, num_query_tokens, qformer_config.hidden_size)
        
        with torch.no_grad():
            outputs = model(
                query_embeds=query_tokens,
                encoder_hidden_states=encoder_hidden_states,
            )
        
        assert hasattr(outputs, "last_hidden_state")
        assert outputs.last_hidden_state.shape == (batch_size, num_query_tokens, qformer_config.hidden_size)
        
        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"QFormerModel - First 5 outputs: {first_output}")


class TestBlip2VisionEmbeddings:
    """Tests for Blip2VisionEmbeddings (low-level component)."""

    def test_vision_embeddings_import(self):
        """Test that VisionEmbeddings can be imported."""
        assert hasattr(modeling_blip_2, "Blip2VisionEmbeddings")

    def test_vision_embeddings_forward_shape_and_values(self):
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
        embeddings.eval()
        
        # Fixed input
        pixel_values = torch.randn(2, 3, 56, 56)
        
        with torch.no_grad():
            output = embeddings(pixel_values)
        
        # Expected patches: (56/14)^2 = 16, +1 cls token = 17
        expected_seq_len = 17
        assert output.shape == (2, expected_seq_len, 64)
        
        # Record output values
        first_output = output[0, 0, :5].numpy()
        print(f"VisionEmbeddings - First 5 outputs: {first_output}")
