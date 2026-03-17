"""ALIGN MindSpore modeling tests with deterministic weights and inputs.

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

from mindspore_code.configuration_align import AlignConfig, AlignTextConfig, AlignVisionConfig
from mindspore_code import modeling_align


RANDOM_SEED = 42


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestAlignTextModelMS:
    """MindSpore tests for AlignTextModel with fixed weights and inputs."""

    def test_align_text_model_import(self):
        """Test that AlignTextModel can be imported."""
        assert hasattr(modeling_align, "AlignTextModel")
        assert hasattr(modeling_align, "AlignTextEncoder")
        assert hasattr(modeling_align, "AlignTextEmbeddings")

    def test_align_text_model_construct_output_shape_and_values(self):
        """Test AlignTextModel construct with fixed weights and input."""
        set_mindspore_seed()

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

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.hidden_size)

        # Record output values
        first_hidden = outputs.last_hidden_state[0, 0, :5].asnumpy()
        first_pooler = outputs.pooler_output[0, :5].asnumpy()

        print(f"AlignTextModel MS - First 5 hidden states: {first_hidden}")
        print(f"AlignTextModel MS - First 5 pooler outputs: {first_pooler}")

    def test_align_text_model_with_attention_mask(self):
        """Test AlignTextModel with attention mask."""
        set_mindspore_seed()

        config = AlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )

        model = modeling_align.AlignTextModel(config)

        # Fixed input with attention mask
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = mint.ones((batch_size, seq_len), dtype=mindspore.int32)
        # MindSpore doesn't support item assignment, create new tensor
        mask_np = attention_mask.asnumpy()
        mask_np[0, 8:] = 0
        attention_mask = mindspore.Tensor(mask_np)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"AlignTextModel MS with mask - First 5 outputs: {first_output}")


class TestAlignVisionModelMS:
    """MindSpore tests for AlignVisionModel with fixed weights and inputs."""

    def test_align_vision_model_import(self):
        """Test that AlignVisionModel can be imported."""
        assert hasattr(modeling_align, "AlignVisionModel")
        assert hasattr(modeling_align, "AlignVisionEncoder")
        assert hasattr(modeling_align, "AlignVisionEmbeddings")

    def test_align_vision_model_construct_output_shape_and_values(self):
        """Test AlignVisionModel construct with fixed weights and input."""
        set_mindspore_seed()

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

        # Fixed input - smaller image size for testing
        batch_size = 2
        pixel_values = mint.randn(batch_size, config.num_channels, config.image_size, config.image_size)

        outputs = model(pixel_values=pixel_values)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes
        assert tuple(outputs.pooler_output.shape) == (batch_size, hidden_dim)

        # Record output values
        first_pooler = outputs.pooler_output[0, :5].asnumpy()
        print(f"AlignVisionModel MS - First 5 pooler outputs: {first_pooler}")


class TestAlignModelMS:
    """MindSpore tests for AlignModel (multimodal) with fixed weights and inputs."""

    def test_align_model_import(self):
        """Test that AlignModel can be imported."""
        assert hasattr(modeling_align, "AlignModel")

    def test_align_model_construct_output_shape_and_values(self):
        """Test AlignModel construct with fixed weights and input."""
        set_mindspore_seed()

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

        # Fixed inputs
        batch_size = 2
        seq_len = 16
        input_ids = mint.randint(0, text_config.vocab_size, (batch_size, seq_len))
        pixel_values = mint.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        outputs = model(input_ids=input_ids, pixel_values=pixel_values)

        # Verify output structure
        assert hasattr(outputs, "logits_per_image")
        assert hasattr(outputs, "logits_per_text")
        assert hasattr(outputs, "text_embeds")
        assert hasattr(outputs, "image_embeds")

        # Verify shapes
        assert tuple(outputs.logits_per_image.shape) == (batch_size, batch_size)
        assert tuple(outputs.logits_per_text.shape) == (batch_size, batch_size)
        assert tuple(outputs.text_embeds.shape) == (batch_size, projection_dim)
        assert tuple(outputs.image_embeds.shape) == (batch_size, projection_dim)

        # Record output values
        first_logits = outputs.logits_per_image[0, :5].asnumpy()
        print(f"AlignModel MS - First 5 logits_per_image: {first_logits}")

    def test_align_model_get_text_features(self):
        """Test AlignModel get_text_features method."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, text_config.vocab_size, (batch_size, seq_len))

        text_outputs = model.get_text_features(input_ids=input_ids)

        assert hasattr(text_outputs, "pooler_output")
        assert tuple(text_outputs.pooler_output.shape) == (batch_size, config.projection_dim)

    def test_align_model_get_image_features(self):
        """Test AlignModel get_image_features method."""
        set_mindspore_seed()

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

        batch_size = 2
        pixel_values = mint.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        image_outputs = model.get_image_features(pixel_values=pixel_values)

        assert hasattr(image_outputs, "pooler_output")
        # pooler_output shape is from vision_model, so it matches vision_hidden_dim
        assert tuple(image_outputs.pooler_output.shape) == (batch_size, vision_hidden_dim)
