"""DETR modeling tests (includes config tests per skill spec)"""
import sys
import os

# Add decoupling_code to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_detr import DetrConfig
from modeling_detr import DetrModel

# ========== Config Tests (merged into modeling file) ==========

@pytest.mark.pytorch
def test_detr_config_default():
    """Test DetrConfig defaults"""
    config = DetrConfig()
    assert config.num_queries == 100
    assert config.d_model == 256
    assert config.encoder_layers == 6
    assert config.decoder_layers == 6
    assert config.num_channels == 3

@pytest.mark.pytorch
def test_detr_config_custom():
    """Test DetrConfig with custom values"""
    config = DetrConfig(
        num_queries=50,
        d_model=128,
        encoder_layers=3,
        decoder_layers=3,
    )
    assert config.num_queries == 50
    assert config.d_model == 128

# ========== Modeling Tests ==========

@pytest.fixture
def small_config():
    """Small config for testing"""
    return DetrConfig(
        num_channels=3,
        num_queries=10,
        d_model=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        encoder_ffn_dim=128,
        decoder_ffn_dim=128,
        dropout=0.0,
    )

@pytest.mark.pytorch
def test_detr_backbone(small_config):
    """Test DETR backbone"""
    from modeling_detr import DetrBackbone
    
    backbone = DetrBackbone(small_config.num_channels, small_config.d_model)
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    output = backbone(pixel_values)
    
    # After 2 downsamplings (conv1 + maxpool): 64 -> 32 -> 16
    assert output.shape == (batch_size, small_config.d_model, 16, 16)

@pytest.mark.pytorch
def test_detr_position_embedding(small_config):
    """Test DETR position embedding"""
    from modeling_detr import DetrSinePositionEmbedding
    
    pos_embed = DetrSinePositionEmbedding(small_config.d_model)
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    pos = pos_embed(pixel_values)
    
    assert pos.shape == (batch_size, small_config.d_model, 64, 64)

@pytest.mark.pytorch
def test_detr_model_forward(small_config):
    """Test DETR model forward pass"""
    model = DetrModel(small_config)
    model.eval()
    
    batch_size = 2
    pixel_values = torch.randn(batch_size, 3, 64, 64)
    
    with torch.no_grad():
        outputs = model(pixel_values)
    
    # Decoder output: (batch, num_queries, d_model)
    assert outputs.last_hidden_state.shape == (batch_size, small_config.num_queries, small_config.d_model)
    # Encoder output: (batch, seq_len, d_model) where seq_len depends on image size
    assert outputs.encoder_hidden_states.shape[0] == batch_size
    assert outputs.encoder_hidden_states.shape[2] == small_config.d_model

@pytest.mark.pytorch
def test_detr_encoder_decoder(small_config):
    """Test DETR encoder and decoder separately"""
    from modeling_detr import DetrEncoder, DetrDecoder
    
    encoder = DetrEncoder(small_config)
    decoder = DetrDecoder(small_config)
    
    batch_size = 2
    seq_len = 16  # Simplified sequence length
    
    # Encoder input
    encoder_input = torch.randn(batch_size, seq_len, small_config.d_model)
    encoder_output = encoder(encoder_input)
    assert encoder_output.shape == (batch_size, seq_len, small_config.d_model)
    
    # Decoder input (object queries)
    decoder_input = torch.randn(batch_size, small_config.num_queries, small_config.d_model)
    decoder_output = decoder(decoder_input, encoder_output)
    assert decoder_output.shape == (batch_size, small_config.num_queries, small_config.d_model)

@pytest.mark.pytorch
def test_detr_object_queries(small_config):
    """Test DETR object queries"""
    model = DetrModel(small_config)
    
    # Check query embeddings
    assert model.query_position_embeddings.weight.shape == (small_config.num_queries, small_config.d_model)
    
    # Check query embeddings are learnable
    assert model.query_position_embeddings.weight.requires_grad == True

@pytest.mark.pytorch
def test_detr_with_different_image_sizes(small_config):
    """Test DETR with different image sizes"""
    model = DetrModel(small_config)
    model.eval()
    
    batch_size = 2
    
    # Test with 128x128
    pixel_values_128 = torch.randn(batch_size, 3, 128, 128)
    with torch.no_grad():
        outputs_128 = model(pixel_values_128)
    assert outputs_128.last_hidden_state.shape[1] == small_config.num_queries
    
    # Test with 32x32
    pixel_values_32 = torch.randn(batch_size, 3, 32, 32)
    with torch.no_grad():
        outputs_32 = model(pixel_values_32)
    assert outputs_32.last_hidden_state.shape[1] == small_config.num_queries
