"""BridgeTower PyTorch vs MindSpore consistency test"""

import sys
import os

import pytest
import numpy as np

# Import both PyTorch and MindSpore
torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# PyTorch imports
from decoupling_code.configuration_bridgetower import (
    BridgeTowerConfig as PTBridgeTowerConfig,
    BridgeTowerTextConfig as PTBridgeTowerTextConfig,
    BridgeTowerVisionConfig as PTBridgeTowerVisionConfig,
)
from decoupling_code import modeling_bridgetower as pt_modeling

# MindSpore imports
from mindspore_code.configuration_bridgetower import (
    BridgeTowerConfig as MSBridgeTowerConfig,
    BridgeTowerTextConfig as MSBridgeTowerTextConfig,
    BridgeTowerVisionConfig as MSBridgeTowerVisionConfig,
)
from mindspore_code import modeling_bridgetower as ms_modeling

pytestmark = pytest.mark.consistency


def create_pt_config():
    """Create PyTorch config for testing."""
    return PTBridgeTowerConfig(
        hidden_size=64,
        num_hidden_layers=2,
        link_tower_type="add",
        share_link_tower_layers=True,
        text_config=PTBridgeTowerTextConfig(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=64,
        ),
        vision_config=PTBridgeTowerVisionConfig(
            hidden_size=64,
            num_hidden_layers=4,
            image_size=32,
            patch_size=8,
        ),
    )


def create_ms_config():
    """Create MindSpore config for testing."""
    return MSBridgeTowerConfig(
        hidden_size=64,
        num_hidden_layers=2,
        link_tower_type="add",
        share_link_tower_layers=True,
        text_config=MSBridgeTowerTextConfig(
            vocab_size=100,
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=128,
            max_position_embeddings=64,
        ),
        vision_config=MSBridgeTowerVisionConfig(
            hidden_size=64,
            num_hidden_layers=4,
            image_size=32,
            patch_size=8,
        ),
    )


def test_config_consistency():
    """Test that PyTorch and MindSpore configs have same default values."""
    pt_config = PTBridgeTowerConfig()
    ms_config = MSBridgeTowerConfig()

    assert pt_config.hidden_size == ms_config.hidden_size
    assert pt_config.num_hidden_layers == ms_config.num_hidden_layers
    assert pt_config.num_attention_heads == ms_config.num_attention_heads
    assert pt_config.link_tower_type == ms_config.link_tower_type


def test_vision_model_output_shapes():
    """Test that vision model outputs have same shapes."""
    # Create configs
    pt_config = PTBridgeTowerVisionConfig(
        hidden_size=64,
        num_hidden_layers=2,
        image_size=32,
        patch_size=8,
    )
    ms_config = MSBridgeTowerVisionConfig(
        hidden_size=64,
        num_hidden_layers=2,
        image_size=32,
        patch_size=8,
    )

    # Create models
    pt_model = pt_modeling.BridgeTowerVisionModel(pt_config)
    ms_model = ms_modeling.BridgeTowerVisionModel(ms_config)

    # Create inputs
    batch_size = 2
    pt_pixel_values = torch.randn(batch_size, 3, 32, 32)
    ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

    # Forward pass
    pt_model.eval()
    with torch.no_grad():
        pt_output = pt_model(pt_pixel_values)

    ms_output = ms_model(ms_pixel_values)

    # Compare shapes
    assert pt_output.shape == tuple(ms_output.shape), \
        f"Vision model output shape mismatch: PyTorch {pt_output.shape} vs MindSpore {ms_output.shape}"


def test_text_model_output_shapes():
    """Test that text model outputs have same shapes."""
    # Create configs
    pt_config = PTBridgeTowerTextConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
    )
    ms_config = MSBridgeTowerTextConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
    )

    # Create models
    pt_model = pt_modeling.BridgeTowerTextModel(pt_config)
    ms_model = ms_modeling.BridgeTowerTextModel(ms_config)

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_input_ids = torch.randint(0, 100, (batch_size, seq_length))
    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

    # Forward pass
    pt_model.eval()
    with torch.no_grad():
        pt_output = pt_model(pt_input_ids)

    ms_output = ms_model(ms_input_ids)

    # Compare shapes
    assert pt_output.last_hidden_state.shape == tuple(ms_output.last_hidden_state.shape), \
        f"Text model last_hidden_state shape mismatch"
    assert pt_output.pooler_output.shape == tuple(ms_output.pooler_output.shape), \
        f"Text model pooler_output shape mismatch"


def test_full_model_output_shapes():
    """Test that full BridgeTower model outputs have same shapes."""
    # Create configs
    pt_config = create_pt_config()
    ms_config = create_ms_config()

    # Create models
    pt_model = pt_modeling.BridgeTowerModel(pt_config)
    ms_model = ms_modeling.BridgeTowerModel(ms_config)

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_input_ids = torch.randint(0, 100, (batch_size, seq_length))
    pt_pixel_values = torch.randn(batch_size, 3, 32, 32)

    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
    ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

    # Forward pass
    pt_model.eval()
    with torch.no_grad():
        pt_output = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)

    ms_output = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)

    # Compare shapes
    assert pt_output.text_features.shape == tuple(ms_output.text_features.shape), \
        f"text_features shape mismatch: {pt_output.text_features.shape} vs {ms_output.text_features.shape}"
    assert pt_output.image_features.shape == tuple(ms_output.image_features.shape), \
        f"image_features shape mismatch: {pt_output.image_features.shape} vs {ms_output.image_features.shape}"
    assert pt_output.pooler_output.shape == tuple(ms_output.pooler_output.shape), \
        f"pooler_output shape mismatch: {pt_output.pooler_output.shape} vs {ms_output.pooler_output.shape}"


def test_masked_lm_output_shapes():
    """Test that masked LM model outputs have same shapes."""
    # Create configs
    pt_config = create_pt_config()
    ms_config = create_ms_config()

    # Create models
    pt_model = pt_modeling.BridgeTowerForMaskedLM(pt_config)
    ms_model = ms_modeling.BridgeTowerForMaskedLM(ms_config)

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_input_ids = torch.randint(0, 100, (batch_size, seq_length))
    pt_pixel_values = torch.randn(batch_size, 3, 32, 32)

    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
    ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

    # Forward pass
    pt_model.eval()
    with torch.no_grad():
        pt_output = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)

    ms_output = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)

    # Compare logits shape
    assert pt_output.logits.shape == tuple(ms_output.logits.shape), \
        f"MLM logits shape mismatch: {pt_output.logits.shape} vs {ms_output.logits.shape}"


def test_image_text_retrieval_output_shapes():
    """Test that image-text retrieval model outputs have same shapes."""
    # Create configs
    pt_config = create_pt_config()
    ms_config = create_ms_config()

    # Create models
    pt_model = pt_modeling.BridgeTowerForImageAndTextRetrieval(pt_config)
    ms_model = ms_modeling.BridgeTowerForImageAndTextRetrieval(ms_config)

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_input_ids = torch.randint(0, 100, (batch_size, seq_length))
    pt_pixel_values = torch.randn(batch_size, 3, 32, 32)

    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
    ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

    # Forward pass
    pt_model.eval()
    with torch.no_grad():
        pt_output = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)

    ms_output = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)

    # Compare logits shape
    assert pt_output.logits.shape == tuple(ms_output.logits.shape), \
        f"ITM logits shape mismatch: {pt_output.logits.shape} vs {ms_output.logits.shape}"


def test_contrastive_learning_output_shapes():
    """Test that contrastive learning model outputs have same shapes."""
    # Create configs
    pt_config = create_pt_config()
    ms_config = create_ms_config()

    # Create models
    pt_model = pt_modeling.BridgeTowerForContrastiveLearning(pt_config)
    ms_model = ms_modeling.BridgeTowerForContrastiveLearning(ms_config)

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_input_ids = torch.randint(0, 100, (batch_size, seq_length))
    pt_pixel_values = torch.randn(batch_size, 3, 32, 32)

    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
    ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())

    # Forward pass
    pt_model.eval()
    with torch.no_grad():
        pt_output = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)

    ms_output = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)

    # Compare embeddings shapes
    assert pt_output.text_embeds.shape == tuple(ms_output.text_embeds.shape), \
        f"text_embeds shape mismatch: {pt_output.text_embeds.shape} vs {ms_output.text_embeds.shape}"
    assert pt_output.image_embeds.shape == tuple(ms_output.image_embeds.shape), \
        f"image_embeds shape mismatch: {pt_output.image_embeds.shape} vs {ms_output.image_embeds.shape}"
    assert pt_output.cross_embeds.shape == tuple(ms_output.cross_embeds.shape), \
        f"cross_embeds shape mismatch: {pt_output.cross_embeds.shape} vs {ms_output.cross_embeds.shape}"
