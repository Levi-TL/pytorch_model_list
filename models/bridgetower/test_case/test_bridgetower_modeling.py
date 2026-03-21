"""BridgeTower PyTorch tests (config + modeling)"""

import sys
import os

import pytest
import torch

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_bridgetower import (
    BridgeTowerConfig,
    BridgeTowerTextConfig,
    BridgeTowerVisionConfig,
)
from decoupling_code import modeling_bridgetower as modeling

pytestmark = pytest.mark.pytorch


# ========== Config Tests ==========

def test_bridgetower_vision_config_default():
    """Test default vision config values."""
    config = BridgeTowerVisionConfig()
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_channels == 3
    assert config.patch_size == 16
    assert config.image_size == 288


def test_bridgetower_text_config_default():
    """Test default text config values."""
    config = BridgeTowerTextConfig()
    assert config.vocab_size == 50265
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12
    assert config.intermediate_size == 3072


def test_bridgetower_config_default():
    """Test default main config values."""
    config = BridgeTowerConfig()
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 6
    assert config.num_attention_heads == 12
    assert config.link_tower_type == "add"
    assert config.share_cross_modal_transformer_layers is True
    assert config.share_link_tower_layers is False


def test_bridgetower_config_custom():
    """Test custom config creation."""
    config = BridgeTowerConfig(
        hidden_size=512,
        num_hidden_layers=4,
        link_tower_type="scaled_add",
        share_link_tower_layers=True,
    )
    assert config.hidden_size == 512
    assert config.num_hidden_layers == 4
    assert config.link_tower_type == "scaled_add"
    assert config.share_link_tower_layers is True


def test_bridgetower_config_save_load(tmp_path):
    """Test config save and load."""
    config = BridgeTowerConfig(
        hidden_size=512,
        num_hidden_layers=4,
    )
    save_path = tmp_path / "config"
    config.save_pretrained(save_path)

    loaded_config = BridgeTowerConfig.from_pretrained(save_path)
    assert loaded_config.hidden_size == 512
    assert loaded_config.num_hidden_layers == 4


# ========== Modeling Tests ==========

def test_import_modeling_bridgetower():
    """Test that modeling module can be imported."""
    assert hasattr(modeling, "BridgeTowerModel")
    assert hasattr(modeling, "BridgeTowerTextModel")
    assert hasattr(modeling, "BridgeTowerVisionModel")
    assert hasattr(modeling, "BridgeTowerForMaskedLM")
    assert hasattr(modeling, "BridgeTowerForImageAndTextRetrieval")
    assert hasattr(modeling, "BridgeTowerForContrastiveLearning")


def test_bridgetower_vision_model_forward():
    """Test vision model forward pass."""
    config = BridgeTowerVisionConfig(
        hidden_size=128,
        num_hidden_layers=2,
        image_size=64,
        patch_size=8,
    )
    model = modeling.BridgeTowerVisionModel(config)
    model.eval()

    # Create dummy image input
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)

    with torch.no_grad():
        outputs = model(pixel_values)

    # Check output shape
    # num_patches = (64/8)^2 = 64, + 1 for cls token
    num_patches = 64
    expected_shape = (config.num_hidden_layers, batch_size, 65, config.hidden_size)
    assert outputs.shape == expected_shape, f"Expected {expected_shape}, got {outputs.shape}"


def test_bridgetower_text_model_forward():
    """Test text model forward pass."""
    config = BridgeTowerTextConfig(
        vocab_size=1000,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=128,
    )
    model = modeling.BridgeTowerTextModel(config)
    model.eval()

    # Create dummy text input
    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids)

    # Check output shapes
    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, config.hidden_size)


def test_bridgetower_model_forward():
    """Test full BridgeTower model forward pass."""
    config = BridgeTowerConfig(
        hidden_size=128,
        num_hidden_layers=2,
        text_config=BridgeTowerTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,  # Must be > num_hidden_layers for cross-modal
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        ),
        vision_config=BridgeTowerVisionConfig(
            hidden_size=128,
            num_hidden_layers=4,  # Must be > num_hidden_layers for cross-modal
            image_size=64,
            patch_size=8,
        ),
    )
    model = modeling.BridgeTowerModel(config)
    model.eval()

    # Create dummy inputs
    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length))
    pixel_values = torch.randn(batch_size, 3, 64, 64)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, pixel_values=pixel_values)

    # Check output shapes
    assert outputs.text_features.shape[0] == batch_size
    assert outputs.image_features.shape[0] == batch_size
    assert outputs.pooler_output.shape == (batch_size, config.hidden_size * 2)


def test_bridgetower_masked_lm_forward():
    """Test BridgeTower for masked LM forward pass."""
    config = BridgeTowerConfig(
        hidden_size=128,
        num_hidden_layers=2,
        text_config=BridgeTowerTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=256,
        ),
        vision_config=BridgeTowerVisionConfig(
            hidden_size=128,
            num_hidden_layers=4,
            image_size=64,
            patch_size=8,
        ),
    )
    model = modeling.BridgeTowerForMaskedLM(config)
    model.eval()

    # Create dummy inputs
    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length))
    pixel_values = torch.randn(batch_size, 3, 64, 64)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, pixel_values=pixel_values)

    # Check logits shape
    assert outputs.logits.shape == (batch_size, seq_length, config.text_config.vocab_size)


def test_bridgetower_image_text_retrieval_forward():
    """Test BridgeTower for image-text retrieval forward pass."""
    config = BridgeTowerConfig(
        hidden_size=128,
        num_hidden_layers=2,
        text_config=BridgeTowerTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=256,
        ),
        vision_config=BridgeTowerVisionConfig(
            hidden_size=128,
            num_hidden_layers=4,
            image_size=64,
            patch_size=8,
        ),
    )
    model = modeling.BridgeTowerForImageAndTextRetrieval(config)
    model.eval()

    # Create dummy inputs
    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length))
    pixel_values = torch.randn(batch_size, 3, 64, 64)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, pixel_values=pixel_values)

    # Check logits shape (binary classification)
    assert outputs.logits.shape == (batch_size, 2)


def test_bridgetower_contrastive_learning_forward():
    """Test BridgeTower for contrastive learning forward pass."""
    config = BridgeTowerConfig(
        hidden_size=128,
        num_hidden_layers=2,
        text_config=BridgeTowerTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=4,
            intermediate_size=256,
        ),
        vision_config=BridgeTowerVisionConfig(
            hidden_size=128,
            num_hidden_layers=4,
            image_size=64,
            patch_size=8,
        ),
    )
    model = modeling.BridgeTowerForContrastiveLearning(config)
    model.eval()

    # Create dummy inputs
    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length))
    pixel_values = torch.randn(batch_size, 3, 64, 64)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, pixel_values=pixel_values)

    # Check embeddings exist
    assert outputs.text_embeds is not None
    assert outputs.image_embeds is not None
    assert outputs.cross_embeds is not None


def test_bridgetower_with_attention_mask():
    """Test BridgeTower with attention mask."""
    config = BridgeTowerConfig(
        hidden_size=64,
        num_hidden_layers=2,
        text_config=BridgeTowerTextConfig(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=128,
        ),
        vision_config=BridgeTowerVisionConfig(
            hidden_size=64,
            num_hidden_layers=4,
            image_size=32,
            patch_size=8,
        ),
    )
    model = modeling.BridgeTowerModel(config)
    model.eval()

    # Create dummy inputs with attention mask
    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length))
    attention_mask = torch.ones(batch_size, seq_length)
    attention_mask[0, 10:] = 0  # Mask last 6 tokens of first sample
    pixel_values = torch.randn(batch_size, 3, 32, 32)

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
        )

    # Check outputs exist
    assert outputs.text_features is not None
    assert outputs.image_features is not None
    assert outputs.pooler_output is not None


def test_link_tower_types():
    """Test different link tower types."""
    for link_type in ["add", "scaled_add", "interpolate"]:
        config = BridgeTowerConfig(
            hidden_size=64,
            num_hidden_layers=2,
            link_tower_type=link_type,
            share_link_tower_layers=True,
            text_config=BridgeTowerTextConfig(
                vocab_size=100,
                hidden_size=64,
                num_hidden_layers=4,
                num_attention_heads=2,
                intermediate_size=128,
            ),
            vision_config=BridgeTowerVisionConfig(
                hidden_size=64,
                num_hidden_layers=4,
                image_size=32,
                patch_size=8,
            ),
        )
        model = modeling.BridgeTowerModel(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length))
        pixel_values = torch.randn(batch_size, 3, 32, 32)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, pixel_values=pixel_values)

        assert outputs is not None
