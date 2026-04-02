"""AIMv2 MindSpore modeling tests.

Tests for the converted MindSpore AIMv2 model with fixed seed.
"""

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aimv2 import Aimv2Config, Aimv2VisionConfig, Aimv2TextConfig
from mindspore_code import modeling_aimv2


RANDOM_SEED = 42


def set_mindspore_seed(seed=RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestAimv2ModelingImportMS:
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


class TestAimv2VisionModelMS:
    """MindSpore tests for Aimv2VisionModel with fixed seed."""

    def test_aimv2_vision_model_construct_output_shape(self):
        """Test Aimv2VisionModel construct pass with deterministic input."""
        set_mindspore_seed()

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

        batch_size = 2
        pixel_values = mindspore.Tensor(mint.randn(batch_size, 3, 224, 224).asnumpy())

        outputs = model(pixel_values=pixel_values)

        num_patches = (config.image_size // config.patch_size) ** 2
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, num_patches, config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"Aimv2VisionModel MS - First 5 outputs: {first_output}")

    def test_aimv2_vision_embeddings_construct(self):
        """Test Aimv2VisionEmbeddings construct pass."""
        set_mindspore_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            num_channels=3,
            image_size=224,
            patch_size=14,
            is_native=False,
        )
        embeddings = modeling_aimv2.Aimv2VisionEmbeddings(config)

        batch_size = 2
        pixel_values = mindspore.Tensor(mint.randn(batch_size, 3, 224, 224).asnumpy())

        output = embeddings(pixel_values)

        num_patches = (config.image_size // config.patch_size) ** 2
        assert tuple(output.shape) == (batch_size, num_patches, config.hidden_size)


class TestAimv2TextModelMS:
    """MindSpore tests for Aimv2TextModel with fixed seed."""

    def test_aimv2_text_model_construct_output_shape(self):
        """Test Aimv2TextModel construct pass with deterministic input."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        outputs = model(input_ids=input_ids)

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"Aimv2TextModel MS - First 5 outputs: {first_output}")

    def test_aimv2_text_model_with_attention_mask(self):
        """Test Aimv2TextModel with attention mask."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = mint.ones((batch_size, seq_len), dtype=mindspore.int64)
        attention_mask[0, 8:] = 0

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)


class TestAimv2TextEmbeddingsMS:
    """Test text embeddings."""

    def test_aimv2_text_embeddings_construct(self):
        """Test Aimv2TextEmbeddings construct pass."""
        set_mindspore_seed()

        config = Aimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            max_position_embeddings=77,
        )
        embeddings = modeling_aimv2.Aimv2TextEmbeddings(config)

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        output = embeddings(input_ids)

        assert tuple(output.shape) == (batch_size, seq_len, config.hidden_size)


class TestAimv2ModelMS:
    """MindSpore tests for Aimv2Model (vision-text joint model) with fixed seed."""

    def test_aimv2_model_construct_output_shape(self):
        """Test Aimv2Model construct pass with deterministic input."""
        set_mindspore_seed()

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

        batch_size = 2
        pixel_values = mindspore.Tensor(mint.randn(batch_size, 3, 224, 224).asnumpy())
        input_ids = mint.randint(0, text_config.vocab_size, (batch_size, 16))

        outputs = model(pixel_values=pixel_values, input_ids=input_ids)

        assert tuple(outputs.logits_per_image.shape) == (batch_size, batch_size)
        assert tuple(outputs.logits_per_text.shape) == (batch_size, batch_size)
        assert tuple(outputs.image_embeds.shape) == (batch_size, config.projection_dim)
        assert tuple(outputs.text_embeds.shape) == (batch_size, config.projection_dim)

    def test_aimv2_get_image_features(self):
        """Test get_image_features method."""
        set_mindspore_seed()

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

        batch_size = 2
        pixel_values = mindspore.Tensor(mint.randn(batch_size, 3, 224, 224).asnumpy())

        outputs = model.get_image_features(pixel_values=pixel_values)

        assert tuple(outputs.pooler_output.shape) == (batch_size, config.projection_dim)

    def test_aimv2_get_text_features(self):
        """Test get_text_features method."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, text_config.vocab_size, (batch_size, seq_len))

        outputs = model.get_text_features(input_ids=input_ids)

        assert tuple(outputs.pooler_output.shape) == (batch_size, config.projection_dim)


class TestAimv2ComponentsMS:
    """Test individual components."""

    def test_aimv2_rms_norm(self):
        """Test Aimv2RMSNorm."""
        set_mindspore_seed()

        hidden_size = 128
        rms_norm = modeling_aimv2.Aimv2RMSNorm(hidden_size, eps=1e-6)

        batch_size, seq_len = 2, 16
        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, hidden_size).asnumpy())

        output = rms_norm(hidden_states)

        assert tuple(output.shape) == (batch_size, seq_len, hidden_size)

    def test_aimv2_mlp(self):
        """Test Aimv2MLP."""
        set_mindspore_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            hidden_act="silu",
            mlp_bias=False,
        )
        mlp = modeling_aimv2.Aimv2MLP(config)

        batch_size, seq_len = 2, 16
        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, config.hidden_size).asnumpy())

        output = mlp(hidden_states)

        assert tuple(output.shape) == (batch_size, seq_len, config.hidden_size)

    def test_aimv2_attention(self):
        """Test Aimv2Attention."""
        set_mindspore_seed()

        config = Aimv2VisionConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_dropout=0.0,
            qkv_bias=False,
        )
        attention = modeling_aimv2.Aimv2Attention(config)

        batch_size, seq_len = 2, 16
        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, config.hidden_size).asnumpy())

        attn_output, _ = attention(hidden_states)

        assert tuple(attn_output.shape) == (batch_size, seq_len, config.hidden_size)


class TestAimv2ConfigMS:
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
