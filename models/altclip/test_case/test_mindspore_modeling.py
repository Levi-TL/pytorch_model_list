"""AltCLIP MindSpore modeling tests with deterministic weights and inputs.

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

from mindspore_code.configuration_altclip import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig
from mindspore_code import modeling_altclip


RANDOM_SEED = 42


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestAltCLIPTextModelMS:
    """MindSpore tests for AltCLIPTextModel with fixed weights and inputs."""

    def test_altclip_text_model_import(self):
        """Test that AltCLIPTextModel can be imported."""
        assert hasattr(modeling_altclip, "AltCLIPTextModel")
        assert hasattr(modeling_altclip, "AltRobertaModel")

    def test_altclip_text_model_construct_output_shape_and_values(self):
        """Test AltCLIPTextModel construct with fixed weights and input."""
        set_mindspore_seed()

        config = AltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )

        model = modeling_altclip.AltCLIPTextModel(config)

        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.project_dim)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.project_dim)

        # Record output values
        first_hidden = outputs.last_hidden_state[0, 0, :5].asnumpy()
        first_pooler = outputs.pooler_output[:5].asnumpy()

        print(f"AltCLIPTextModel MS - First 5 hidden states: {first_hidden}")
        print(f"AltCLIPTextModel MS - First 5 pooler outputs: {first_pooler}")


class TestAltCLIPVisionModelMS:
    """MindSpore tests for AltCLIPVisionModel with fixed weights and inputs."""

    def test_altclip_vision_model_import(self):
        """Test that AltCLIPVisionModel can be imported."""
        assert hasattr(modeling_altclip, "AltCLIPVisionModel")
        assert hasattr(modeling_altclip, "AltCLIPVisionTransformer")

    def test_altclip_vision_model_construct_output_shape_and_values(self):
        """Test AltCLIPVisionModel construct with fixed weights and input."""
        set_mindspore_seed()

        config = AltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )

        model = modeling_altclip.AltCLIPVisionModel(config)

        # Fixed input - smaller image size for testing
        batch_size = 2
        pixel_values = mint.randn(batch_size, config.num_channels, config.image_size, config.image_size)

        outputs = model(pixel_values=pixel_values)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes
        expected_num_patches = (config.image_size // config.patch_size) ** 2 + 1  # +1 for class token
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, expected_num_patches, config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.hidden_size)

        # Record output values
        first_pooler = outputs.pooler_output[0, :5].asnumpy()
        print(f"AltCLIPVisionModel MS - First 5 pooler outputs: {first_pooler}")


class TestAltCLIPModelMS:
    """MindSpore tests for AltCLIPModel (multimodal) with fixed weights and inputs."""

    def test_altclip_model_import(self):
        """Test that AltCLIPModel can be imported."""
        assert hasattr(modeling_altclip, "AltCLIPModel")

    def test_altclip_model_construct_output_shape_and_values(self):
        """Test AltCLIPModel construct with fixed weights and input."""
        set_mindspore_seed()

        text_config = AltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )

        vision_config = AltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )

        config = AltCLIPConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=64,
        )

        model = modeling_altclip.AltCLIPModel(config)

        # Fixed inputs
        batch_size = 2
        seq_len = 16
        input_ids = mint.randint(0, text_config.vocab_size, (batch_size, seq_len))
        pixel_values = mint.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        # Use return_dict=True to get AltCLIPOutput object instead of tuple
        outputs = model(input_ids=input_ids, pixel_values=pixel_values, return_dict=True)

        # Verify output structure
        assert hasattr(outputs, "logits_per_image")
        assert hasattr(outputs, "logits_per_text")
        assert hasattr(outputs, "text_embeds")
        assert hasattr(outputs, "image_embeds")

        # Verify shapes
        assert tuple(outputs.logits_per_image.shape) == (batch_size, batch_size)
        assert tuple(outputs.logits_per_text.shape) == (batch_size, batch_size)
        assert tuple(outputs.text_embeds.shape) == (batch_size, config.projection_dim)
        assert tuple(outputs.image_embeds.shape) == (batch_size, config.projection_dim)

        # Record output values
        first_logits = outputs.logits_per_image[0, :5].asnumpy()
        print(f"AltCLIPModel MS - First 5 logits_per_image: {first_logits}")

    def test_altclip_model_get_text_features(self):
        """Test AltCLIPModel get_text_features method."""
        set_mindspore_seed()

        text_config = AltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )

        vision_config = AltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )

        config = AltCLIPConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=64,
        )

        model = modeling_altclip.AltCLIPModel(config)

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, text_config.vocab_size, (batch_size, seq_len))

        text_outputs = model.get_text_features(input_ids=input_ids)

        assert hasattr(text_outputs, "pooler_output")
        assert tuple(text_outputs.pooler_output.shape) == (batch_size, config.projection_dim)

    def test_altclip_model_get_image_features(self):
        """Test AltCLIPModel get_image_features method."""
        set_mindspore_seed()

        text_config = AltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )

        vision_config = AltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )

        config = AltCLIPConfig(
            text_config=text_config,
            vision_config=vision_config,
            projection_dim=64,
        )

        model = modeling_altclip.AltCLIPModel(config)

        batch_size = 2
        pixel_values = mint.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        image_outputs = model.get_image_features(pixel_values=pixel_values)

        assert hasattr(image_outputs, "pooler_output")
        assert tuple(image_outputs.pooler_output.shape) == (batch_size, config.projection_dim)
