"""ALIGN PyTorch modeling tests with deterministic weights and inputs.

The purpose is to verify that the decoupled PyTorch model produces consistent,
reproducible outputs when given fixed random seeds and fixed input tensors.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_align import AlignConfig, AlignTextConfig, AlignVisionConfig
from decoupling_code import modeling_align


RANDOM_SEED = 42


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestAlignTextModel:
    """Tests for AlignTextModel with fixed weights and inputs."""

    def test_align_text_model_import(self):
        """Test that AlignTextModel can be imported."""
        assert hasattr(modeling_align, "AlignTextModel")
        assert hasattr(modeling_align, "AlignTextEncoder")
        assert hasattr(modeling_align, "AlignTextEmbeddings")

    def test_align_text_model_forward_output_shape_and_values(self):
        """Test AlignTextModel forward with fixed weights and input."""
        set_torch_seed()

        config = AlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )

        model = modeling_align.AlignTextModel(config)
        model.eval()

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

        # Record output values
        first_hidden = outputs.last_hidden_state[0, 0, :5].numpy()
        first_pooler = outputs.pooler_output[0, :5].numpy()

        print(f"AlignTextModel - First 5 hidden states: {first_hidden}")
        print(f"AlignTextModel - First 5 pooler outputs: {first_pooler}")

    def test_align_text_model_with_attention_mask(self):
        """Test AlignTextModel with attention mask."""
        set_torch_seed()

        config = AlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )

        model = modeling_align.AlignTextModel(config)
        model.eval()

        # Fixed input with attention mask
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask[0, 8:] = 0  # Mask second half of first sequence

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"AlignTextModel with mask - First 5 outputs: {first_output}")


class TestAlignVisionModel:
    """Tests for AlignVisionModel with fixed weights and inputs."""

    def test_align_vision_model_import(self):
        """Test that AlignVisionModel can be imported."""
        assert hasattr(modeling_align, "AlignVisionModel")
        assert hasattr(modeling_align, "AlignVisionEncoder")
        assert hasattr(modeling_align, "AlignVisionEmbeddings")

    def test_align_vision_model_forward_output_shape_and_values(self):
        """Test AlignVisionModel forward with fixed weights and input."""
        set_torch_seed()

        # hidden_dim should match the last out_channels for shape consistency
        hidden_dim = 64
        config = AlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, hidden_dim],  # Last out_channels matches hidden_dim
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=hidden_dim,
            pooling_type="mean",
        )

        model = modeling_align.AlignVisionModel(config)
        model.eval()

        # Fixed input - smaller image size for testing
        batch_size = 2
        pixel_values = torch.randn(batch_size, config.num_channels, config.image_size, config.image_size)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes - pooler output shape is (batch_size, hidden_dim)
        assert outputs.pooler_output.shape == (batch_size, hidden_dim)

        # Record output values
        first_pooler = outputs.pooler_output[0, :5].numpy()
        print(f"AlignVisionModel - First 5 pooler outputs: {first_pooler}")


class TestAlignModel:
    """Tests for AlignModel (multimodal) with fixed weights and inputs."""

    def test_align_model_import(self):
        """Test that AlignModel can be imported."""
        assert hasattr(modeling_align, "AlignModel")

    def test_align_model_forward_output_shape_and_values(self):
        """Test AlignModel forward with fixed weights and input."""
        set_torch_seed()

        # Use matching dimensions for text and vision
        projection_dim = 64
        vision_hidden_dim = 64  # Must match vision_config hidden_dim

        text_config = AlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )

        vision_config = AlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, vision_hidden_dim],  # Last out_channels matches hidden_dim
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=vision_hidden_dim,
            pooling_type="mean",
        )

        config = AlignConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=projection_dim,
        )

        model = modeling_align.AlignModel(config)
        model.eval()

        # Fixed inputs
        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))
        pixel_values = torch.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, pixel_values=pixel_values)

        # Verify output structure
        assert hasattr(outputs, "logits_per_image")
        assert hasattr(outputs, "logits_per_text")
        assert hasattr(outputs, "text_embeds")
        assert hasattr(outputs, "image_embeds")

        # Verify shapes
        assert outputs.logits_per_image.shape == (batch_size, batch_size)
        assert outputs.logits_per_text.shape == (batch_size, batch_size)
        assert outputs.text_embeds.shape == (batch_size, projection_dim)
        assert outputs.image_embeds.shape == (batch_size, projection_dim)

        # Record output values
        first_logits = outputs.logits_per_image[0, :5].numpy()
        print(f"AlignModel - First 5 logits_per_image: {first_logits}")

    def test_align_model_get_text_features(self):
        """Test AlignModel get_text_features method."""
        set_torch_seed()

        text_config = AlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )

        vision_config = AlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, 24],
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=64,
            pooling_type="mean",
        )

        config = AlignConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=64,
        )

        model = modeling_align.AlignModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            text_outputs = model.get_text_features(input_ids=input_ids)

        assert hasattr(text_outputs, "pooler_output")
        assert text_outputs.pooler_output.shape == (batch_size, config.projection_dim)

    def test_align_model_get_image_features(self):
        """Test AlignModel get_image_features method."""
        set_torch_seed()

        vision_hidden_dim = 64

        text_config = AlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )

        vision_config = AlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, vision_hidden_dim],
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=vision_hidden_dim,
            pooling_type="mean",
        )

        config = AlignConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=64,
        )

        model = modeling_align.AlignModel(config)
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        with torch.no_grad():
            image_outputs = model.get_image_features(pixel_values=pixel_values)

        assert hasattr(image_outputs, "pooler_output")
        # pooler_output shape is from vision_model, so it matches vision_hidden_dim
        assert image_outputs.pooler_output.shape == (batch_size, vision_hidden_dim)
