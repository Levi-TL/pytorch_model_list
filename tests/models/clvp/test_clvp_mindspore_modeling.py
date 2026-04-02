"""CLVP MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_clvp import ClvpConfig, ClvpEncoderConfig
from modeling_clvp import ClvpModel, ClvpEncoder

@pytest.mark.mindspore
def test_mindspore_clvp_encoder_config_default():
    """Test ClvpEncoderConfig defaults in MindSpore"""
    config = ClvpEncoderConfig()
    assert config.vocab_size == 256
    assert config.hidden_size == 768
    assert config.use_rotary_embedding == True

@pytest.mark.mindspore
def test_mindspore_clvp_config_default():
    """Test ClvpConfig defaults in MindSpore"""
    config = ClvpConfig()
    assert config.projection_dim == 768
    assert config.text_config is not None
    assert config.speech_config is not None

@pytest.mark.mindspore
def test_mindspore_clvp_encoder_forward():
    """Test ClvpEncoder forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ClvpEncoderConfig(
        vocab_size=50,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        projection_dim=32,
        attention_dropout=0.0,
        dropout=0.0,
    )
    model = ClvpEncoder(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, config.projection_dim)

@pytest.mark.mindspore
def test_mindspore_clvp_model_forward():
    """Test ClvpModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    encoder_config = ClvpEncoderConfig(
        vocab_size=50,
        hidden_size=64,
        projection_dim=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        attention_dropout=0.0,
        dropout=0.0,
    )
    
    config = ClvpConfig(
        text_config=encoder_config,
        speech_config=encoder_config,
        projection_dim=32,
    )
    model = ClvpModel(config)
    
    batch_size = 2
    input_ids = mnp.randint(0, encoder_config.vocab_size, (batch_size, 10), dtype=mindspore.int32)
    speech_ids = mnp.randint(0, encoder_config.vocab_size, (batch_size, 10), dtype=mindspore.int32)
    
    outputs = model(input_ids=input_ids, speech_ids=speech_ids)
    
    assert outputs.text_embeds is not None
    assert outputs.speech_embeds is not None
    assert outputs.logits_per_text.shape == (batch_size, batch_size)
    assert outputs.logits_per_speech.shape == (batch_size, batch_size)
