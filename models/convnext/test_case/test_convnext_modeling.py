"""ConvNeXT modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_convnext import ConvNextConfig
from modeling_convnext import ConvNextModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_convnext_config_default():
    """Test ConvNextConfig defaults"""
    config = ConvNextConfig()
    assert config.num_channels == 3
    assert config.patch_size == 4
    assert config.num_stages == 4
    assert config.hidden_sizes == [96, 192, 384, 768]
    assert config.depths == [3, 3, 9, 3]
    assert config.layer_scale_init_value == 1e-6
    assert config.drop_path_rate == 0.0

@pytest.mark.pytorch
def test_convnext_config_custom():
    """Test ConvNextConfig with custom values"""
    config = ConvNextConfig(
        num_channels=1,
        patch_size=2,
        hidden_sizes=[32, 64, 128, 256],
        depths=[2, 2, 2, 2],
        layer_scale_init_value=1e-5,
    )
    assert config.num_channels == 1
    assert config.patch_size == 2
    assert config.hidden_sizes == [32, 64, 128, 256]

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return ConvNextConfig(
        num_channels=3,
        patch_size=4,
        image_size=64,
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
    )

@pytest.mark.pytorch
def test_convnext_embeddings(small_config):
    """Test ConvNext embeddings"""
    from modeling_convnext import ConvNextEmbeddings
    
    embeddings = ConvNextEmbeddings(small_config)
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    output = embeddings(pixel_values)
    
    # Expected: (64/4)^2 = 16x16 patches, 16 channels
    assert output.shape == (batch_size, 16, 16, 16)

@pytest.mark.pytorch
def test_convnext_layer(small_config):
    """Test ConvNext block"""
    from modeling_convnext import ConvNextLayer
    
    layer = ConvNextLayer(small_config, dim=32, drop_path=0.0)
    batch_size = 2
    features = torch.randn(batch_size, 32, 16, 16)
    
    output = layer(features)
    
    assert output.shape == features.shape

@pytest.mark.pytorch
def test_convnext_stage(small_config):
    """Test ConvNext stage with downsampling"""
    from modeling_convnext import ConvNextStage
    
    stage = ConvNextStage(small_config, in_channels=16, out_channels=32, depth=2, drop_path_rates=[0.0, 0.0])
    batch_size = 2
    features = torch.randn(batch_size, 16, 16, 16)
    
    output = stage(features)
    
    # Should downsample 2x and change channels
    assert output.shape == (batch_size, 32, 8, 8)

@pytest.mark.pytorch
def test_convnext_model_forward(small_config):
    """Test ConvNextModel forward pass"""
    model = ConvNextModel(small_config)
    model.eval()
    
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values)
    
    # Final stage output
    assert outputs.last_hidden_state.shape[0] == batch_size
    assert outputs.last_hidden_state.shape[1] == small_config.hidden_sizes[-1]
    # Pooled output
    assert outputs.pooler_output.shape == (batch_size, small_config.hidden_sizes[-1])

@pytest.mark.pytorch
def test_convnext_model_with_hidden_states(small_config):
    """Test ConvNextModel with hidden states output"""
    model = ConvNextModel(small_config)
    model.eval()
    
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == small_config.num_stages

@pytest.mark.pytorch
def test_convnext_layer_scale(small_config):
    """Test ConvNext layer scale"""
    from modeling_convnext import ConvNextLayer
    
    # With layer scale
    config_with_scale = small_config
    config_with_scale.layer_scale_init_value = 1e-6
    
    layer = ConvNextLayer(config_with_scale, dim=32, drop_path=0.0)
    assert layer.layer_scale_parameter is not None
    assert layer.layer_scale_parameter.shape == (32,)

@pytest.mark.pytorch
def test_convnext_drop_path(small_config):
    """Test ConvNext drop path"""
    from modeling_convnext import ConvNextDropPath
    
    drop_path = ConvNextDropPath(drop_prob=0.5)
    features = torch.randn(2, 32, 8, 8)
    
    # In eval mode, should return input unchanged
    drop_path.eval()
    output = drop_path(features)
    assert torch.allclose(output, features)
