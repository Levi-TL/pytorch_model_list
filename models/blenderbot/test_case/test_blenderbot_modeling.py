"""Blenderbot modeling tests (includes config tests)"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

import pytest
import torch
from configuration_blenderbot import BlenderbotConfig
from modeling_blenderbot import BlenderbotModel, BlenderbotForConditionalGeneration

# Config Tests
@pytest.mark.pytorch
def test_blenderbot_config_default():
    config = BlenderbotConfig()
    assert config.vocab_size == 8008
    assert config.d_model == 2560
    assert config.encoder_layers == 2

@pytest.mark.pytorch
def test_blenderbot_config_custom():
    config = BlenderbotConfig(vocab_size=1000, d_model=512)
    assert config.vocab_size == 1000
    assert config.d_model == 512

@pytest.mark.pytorch
def test_blenderbot_config_save_load(tmp_path):
    config = BlenderbotConfig(d_model=512, encoder_layers=4)
    save_dir = tmp_path / "blenderbot_config"
    config.save_pretrained(save_dir)
    
    loaded = BlenderbotConfig.from_pretrained(save_dir)
    assert loaded.d_model == 512
    assert loaded.encoder_layers == 4

# Modeling Tests
@pytest.fixture
def small_config():
    return BlenderbotConfig(
        vocab_size=100,
        d_model=128,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        decoder_ffn_dim=512,
        encoder_ffn_dim=512,
        max_position_embeddings=64,
        dropout=0.0,
    )

@pytest.mark.pytorch
def test_blenderbot_model_forward(small_config):
    model = BlenderbotModel(small_config)
    model.eval()
    
    batch_size, seq_len = 2, 10
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)

@pytest.mark.pytorch
def test_blenderbot_conditional_generation(small_config):
    model = BlenderbotForConditionalGeneration(small_config)
    model.eval()
    
    batch_size, seq_len = 1, 5
    input_ids = torch.randint(0, small_config.vocab_size, (batch_size, seq_len))
    
    with torch.no_grad():
        outputs = model(input_ids)
    
    assert outputs.logits.shape == (batch_size, seq_len, small_config.vocab_size)
