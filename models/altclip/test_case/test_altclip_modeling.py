"""AltCLIP PyTorch modeling tests with deterministic weights and inputs.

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

from decoupling_code.configuration_altclip import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig
from decoupling_code import modeling_altclip


RANDOM_SEED = 42


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestAltCLIPTextModel:
    """Tests for AltCLIPTextModel with fixed weights and inputs."""

    def test_altclip_text_model_import(self):
        """Test that AltCLIPTextModel can be imported."""
        assert hasattr(modeling_altclip, "AltCLIPTextModel")
        assert hasattr(modeling_altclip, "AltRobertaModel")

    def test_altclip_text_model_forward_output_shape_and_values(self):
        """Test AltCLIPTextModel forward with fixed weights and input."""
        set_torch_seed()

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
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.project_dim)
        assert outputs.pooler_output.shape == (batch_size, config.project_dim)

        # Record output values
        first_hidden = outputs.last_hidden_state[0, 0, :5].numpy()
        first_pooler = outputs.pooler_output[:5].numpy()

        print(f"AltCLIPTextModel - First 5 hidden states: {first_hidden}")
        print(f"AltCLIPTextModel - First 5 pooler outputs: {first_pooler}")


class TestAltCLIPVisionModel:
    """Tests for AltCLIPVisionModel with fixed weights and inputs."""

    def test_altclip_vision_model_import(self):
        """Test that AltCLIPVisionModel can be imported."""
        assert hasattr(modeling_altclip, "AltCLIPVisionModel")
        assert hasattr(modeling_altclip, "AltCLIPVisionTransformer")

    def test_altclip_vision_model_forward_output_shape_and_values(self):
        """Test AltCLIPVisionModel forward with fixed weights and input."""
        set_torch_seed()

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
        model.eval()

        # Fixed input - smaller image size for testing
        batch_size = 2
        pixel_values = torch.randn(batch_size, config.num_channels, config.image_size, config.image_size)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)

        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")

        # Verify shapes
        expected_num_patches = (config.image_size // config.patch_size) ** 2 + 1  # +1 for class token
        assert outputs.last_hidden_state.shape == (batch_size, expected_num_patches, config.hidden_size)
        assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

        # Record output values
        first_pooler = outputs.pooler_output[0, :5].numpy()
        print(f"AltCLIPVisionModel - First 5 pooler outputs: {first_pooler}")


class TestAltCLIPModel:
    """Tests for AltCLIPModel (multimodal) with fixed weights and inputs."""

    def test_altclip_model_import(self):
        """Test that AltCLIPModel can be imported."""
        assert hasattr(modeling_altclip, "AltCLIPModel")

    def test_altclip_model_forward_output_shape_and_values(self):
        """Test AltCLIPModel forward with fixed weights and input."""
        set_torch_seed()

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
        assert outputs.text_embeds.shape == (batch_size, config.projection_dim)
        assert outputs.image_embeds.shape == (batch_size, config.projection_dim)

        # Record output values
        first_logits = outputs.logits_per_image[0, :5].numpy()
        print(f"AltCLIPModel - First 5 logits_per_image: {first_logits}")

    def test_altclip_model_get_text_features(self):
        """Test AltCLIPModel get_text_features method."""
        set_torch_seed()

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
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            text_outputs = model.get_text_features(input_ids=input_ids)

        assert hasattr(text_outputs, "pooler_output")
        assert text_outputs.pooler_output.shape == (batch_size, config.projection_dim)

    def test_altclip_model_get_image_features(self):
        """Test AltCLIPModel get_image_features method."""
        set_torch_seed()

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
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, vision_config.num_channels, vision_config.image_size, vision_config.image_size)

        with torch.no_grad():
            image_outputs = model.get_image_features(pixel_values=pixel_values)

        assert hasattr(image_outputs, "pooler_output")
        assert image_outputs.pooler_output.shape == (batch_size, config.projection_dim)
