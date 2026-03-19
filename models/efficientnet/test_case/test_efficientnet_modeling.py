"""EfficientNet modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_efficientnet import EfficientNetConfig
from modeling_efficientnet import EfficientNetModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_efficientnet_config_default():
    """Test EfficientNetConfig defaults"""
    config = EfficientNetConfig()
    assert config.num_channels == 3
    assert config.image_size == 600
    assert config.width_coefficient == 2.0
    assert config.depth_coefficient == 3.1
    assert config.hidden_dim == 1280
    assert config.hidden_act == "silu"

@pytest.mark.pytorch
def test_efficientnet_config_custom():
    """Test EfficientNetConfig with custom values"""
    config = EfficientNetConfig(
        num_channels=1,
        image_size=224,
        hidden_dim=512,
        dropout_rate=0.3,
    )
    assert config.num_channels == 1
    assert config.image_size == 224
    assert config.hidden_dim == 512

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return EfficientNetConfig(
        num_channels=3,
        image_size=64,
        hidden_dim=128,
        in_channels=[32, 16, 24],
        out_channels=[16, 24, 40],
        kernel_sizes=[3, 3, 5],
        strides=[2, 2, 2],
        num_block_repeats=[1, 2, 2],
        expand_ratios=[1, 6, 6],
        dropout_rate=0.0,
        drop_connect_rate=0.0,
    )

@pytest.mark.pytorch
def test_efficientnet_embeddings(small_config):
    """Test EfficientNet embeddings (stem)"""
    from modeling_efficientnet import EfficientNetEmbeddings
    
    embeddings = EfficientNetEmbeddings(small_config)
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    output = embeddings(pixel_values)
    
    # After stem conv (stride 2): 64 -> 32
    assert output.shape == (batch_size, 32, 32, 32)

@pytest.mark.pytorch
def test_efficientnet_block(small_config):
    """Test EfficientNet block (MBConv-like)"""
    from modeling_efficientnet import EfficientNetBlock
    
    block = EfficientNetBlock(16, 24, kernel_size=3, stride=1, expand_ratio=6)
    batch_size = 2
    features = torch.randn(batch_size, 16, 16, 16)
    
    output = block(features)
    
    assert output.shape == (batch_size, 24, 16, 16)

@pytest.mark.pytorch
def test_efficientnet_block_with_stride(small_config):
    """Test EfficientNet block with stride (no residual)"""
    from modeling_efficientnet import EfficientNetBlock
    
    block = EfficientNetBlock(16, 24, kernel_size=3, stride=2, expand_ratio=6)
    batch_size = 2
    features = torch.randn(batch_size, 16, 16, 16)
    
    output = block(features)
    
    # After stride 2: 16 -> 8
    assert output.shape == (batch_size, 24, 8, 8)

@pytest.mark.pytorch
def test_efficientnet_encoder(small_config):
    """Test EfficientNet encoder"""
    from modeling_efficientnet import EfficientNetEncoder
    
    encoder = EfficientNetEncoder(small_config)
    batch_size = 2
    features = torch.randn(batch_size, 32, 32, 32)  # After stem
    
    output, all_hidden_states = encoder(features, output_hidden_states=True)
    
    # Output should be last out_channels
    assert output.shape[1] == small_config.out_channels[-1]
    assert len(all_hidden_states) == sum(small_config.num_block_repeats)

@pytest.mark.pytorch
def test_efficientnet_model_forward(small_config):
    """Test EfficientNetModel forward pass"""
    model = EfficientNetModel(small_config)
    model.eval()
    
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values)
    
    # Final output after conv_head
    assert outputs.last_hidden_state.shape[0] == batch_size
    assert outputs.last_hidden_state.shape[1] == small_config.hidden_dim

@pytest.mark.pytorch
def test_efficientnet_with_hidden_states(small_config):
    """Test EfficientNet with hidden states output"""
    model = EfficientNetModel(small_config)
    model.eval()
    
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values, output_hidden_states=True)
    
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) == sum(small_config.num_block_repeats)

@pytest.mark.pytorch
def test_efficientnet_depthwise_conv(small_config):
    """Test EfficientNet depthwise separable convolution"""
    from modeling_efficientnet import EfficientNetBlock
    
    # Block with expand_ratio=1 uses depthwise conv
    block = EfficientNetBlock(16, 16, kernel_size=3, stride=1, expand_ratio=1)
    batch_size = 2
    features = torch.randn(batch_size, 16, 16, 16)
    
    output = block(features)
    
    # Residual connection
    assert output.shape == features.shape

@pytest.mark.pytorch
def test_efficientnet_different_image_sizes(small_config):
    """Test EfficientNet with different image sizes"""
    model = EfficientNetModel(small_config)
    model.eval()
    
    batch_size = 2
    
    # Test with 128x128
    pixel_values_128 = torch.randn(batch_size, 3, 128, 128)
    with torch.no_grad():
        outputs_128 = model(pixel_values_128)
    assert outputs_128.last_hidden_state.shape[0] == batch_size
    assert outputs_128.last_hidden_state.shape[1] == small_config.hidden_dim
    
    # Test with 32x32
    pixel_values_32 = torch.randn(batch_size, 3, 32, 32)
    with torch.no_grad():
        outputs_32 = model(pixel_values_32)
    assert outputs_32.last_hidden_state.shape[0] == batch_size
    assert outputs_32.last_hidden_state.shape[1] == small_config.hidden_dim
