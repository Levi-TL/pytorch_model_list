"""AIMv2 PyTorch modeling tests.

Tests for the decoupled PyTorch AIMv2 model with fixed seed for reproducibility.
"""

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_aimv2 import Aimv2Config, Aimv2VisionConfig, Aimv2TextConfig
from decoupling_code import modeling_aimv2


RANDOM_SEED = 42


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestAimv2ModelingImport:
    """Test that model classes can be imported."""

    def test_import_aimv2_vision_model(self):
        """Test Aimv2VisionModel can be imported."""
        assert hasattr(modeling_aimv2, "Aimv2VisionModel")

    def test_import_aimv2_text_model(self):
        """Test Aimv2TextModel can be imported."""
        assert hasattr(modeling_aimv2, "Aimv2TextModel")

    def test_import_aimv2_model(self):
        """Test Aimv2Model can be imported."""
        assert hasattr(modeling_aimv2, "Aimv2Model")

    def test_import_aimv2_pre_trained_model(self):
        """Test Aimv2PreTrainedModel can be imported."""
        assert hasattr(modeling_aimv2, "Aimv2PreTrainedModel")


class TestAimv2VisionModel:
    """PyTorch tests for Aimv2VisionModel with fixed seed."""

    def test_aimv2_vision_model_forward_output_shape(self):
        """Test Aimv2VisionModel forward pass with deterministic input."""
        set_torch_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_channels=3,
            image_size=224,
            patch_size=14,
            use_head=True,
            is_native=False,
        )
        model = modeling_aimv2.Aimv2VisionModel(config)
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, 224, 224)

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values)

        num_patches = (config.image_size // config.patch_size) ** 2
        assert outputs.last_hidden_state.shape == (batch_size, num_patches, config.hidden_size)
        assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"Aimv2VisionModel - First 5 outputs: {first_output}")

    def test_aimv2_vision_embeddings_forward(self):
        """Test Aimv2VisionEmbeddings forward pass."""
        set_torch_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            num_channels=3,
            image_size=224,
            patch_size=14,
            is_native=False,
        )
        embeddings = modeling_aimv2.Aimv2VisionEmbeddings(config)

        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, 224, 224)

        with torch.no_grad():
            output = embeddings(pixel_values)

        num_patches = (config.image_size // config.patch_size) ** 2
        assert output.shape == (batch_size, num_patches, config.hidden_size)


class TestAimv2TextModel:
    """PyTorch tests for Aimv2TextModel with fixed seed."""

    def test_aimv2_text_model_forward_output_shape(self):
        """Test Aimv2TextModel forward pass with deterministic input."""
        set_torch_seed()

        config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        model = modeling_aimv2.Aimv2TextModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"Aimv2TextModel - First 5 outputs: {first_output}")

    def test_aimv2_text_model_with_attention_mask(self):
        """Test Aimv2TextModel with attention mask."""
        set_torch_seed()

        config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        model = modeling_aimv2.Aimv2TextModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask[0, 8:] = 0

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)


class TestAimv2TextEmbeddings:
    """Test text embeddings."""

    def test_aimv2_text_embeddings_forward(self):
        """Test Aimv2TextEmbeddings forward pass."""
        set_torch_seed()

        config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            max_position_embeddings=77,
        )
        embeddings = modeling_aimv2.Aimv2TextEmbeddings(config)

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            output = embeddings(input_ids)

        assert output.shape == (batch_size, seq_len, config.hidden_size)


class TestAimv2Model:
    """PyTorch tests for Aimv2Model (vision-text joint model) with fixed seed."""

    def test_aimv2_model_forward_output_shape(self):
        """Test Aimv2Model forward pass with deterministic input."""
        set_torch_seed()

        vision_config = Aimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_channels=3,
            image_size=224,
            patch_size=14,
            use_head=True,
            is_native=False,
        )
        text_config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        config = Aimv2Config(
            vision_config=vision_config,
            text_config=text_config,
            projection_dim=64,
        )
        model = modeling_aimv2.Aimv2Model(config)
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, 224, 224)
        input_ids = torch.randint(0, text_config.vocab_size, (batch_size, 16))

        with torch.no_grad():
            outputs = model(pixel_values=pixel_values, input_ids=input_ids)

        assert outputs.logits_per_image.shape == (batch_size, batch_size)
        assert outputs.logits_per_text.shape == (batch_size, batch_size)
        assert outputs.image_embeds.shape == (batch_size, config.projection_dim)
        assert outputs.text_embeds.shape == (batch_size, config.projection_dim)

    def test_aimv2_get_image_features(self):
        """Test get_image_features method."""
        set_torch_seed()

        vision_config = Aimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_channels=3,
            image_size=224,
            patch_size=14,
            use_head=True,
            is_native=False,
        )
        text_config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        config = Aimv2Config(
            vision_config=vision_config,
            text_config=text_config,
            projection_dim=64,
        )
        model = modeling_aimv2.Aimv2Model(config)
        model.eval()

        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, 224, 224)

        with torch.no_grad():
            outputs = model.get_image_features(pixel_values=pixel_values)

        assert outputs.pooler_output.shape == (batch_size, config.projection_dim)

    def test_aimv2_get_text_features(self):
        """Test get_text_features method."""
        set_torch_seed()

        vision_config = Aimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_channels=3,
            image_size=224,
            patch_size=14,
            use_head=True,
            is_native=False,
        )
        text_config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        config = Aimv2Config(
            vision_config=vision_config,
            text_config=text_config,
            projection_dim=64,
        )
        model = modeling_aimv2.Aimv2Model(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, text_config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model.get_text_features(input_ids=input_ids)

        assert outputs.pooler_output.shape == (batch_size, config.projection_dim)


class TestAimv2Components:
    """Test individual components."""

    def test_aimv2_rms_norm(self):
        """Test Aimv2RMSNorm."""
        set_torch_seed()

        hidden_size = 128
        rms_norm = modeling_aimv2.Aimv2RMSNorm(hidden_size, eps=1e-6)

        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)

        with torch.no_grad():
            output = rms_norm(hidden_states)

        assert output.shape == (batch_size, seq_len, hidden_size)

    def test_aimv2_mlp(self):
        """Test Aimv2MLP."""
        set_torch_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            hidden_act="silu",
            mlp_bias=False,
        )
        mlp = modeling_aimv2.Aimv2MLP(config)

        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)

        with torch.no_grad():
            output = mlp(hidden_states)

        assert output.shape == (batch_size, seq_len, config.hidden_size)

    def test_aimv2_attention(self):
        """Test Aimv2Attention."""
        set_torch_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_dropout=0.0,
            qkv_bias=False,
        )
        attention = modeling_aimv2.Aimv2Attention(config)

        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)

        with torch.no_grad():
            attn_output, _ = attention(hidden_states)

        assert attn_output.shape == (batch_size, seq_len, config.hidden_size)


class TestAimv2Config:
    """Test Aimv2Config."""

    def test_vision_config_creation(self):
        """Test creating vision config with small values."""
        config = Aimv2VisionConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=224,
            patch_size=14,
        )
        assert config.hidden_size == 64
        assert config.num_hidden_layers == 2

    def test_text_config_creation(self):
        """Test creating text config with small values."""
        config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            max_position_embeddings=77,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 64
