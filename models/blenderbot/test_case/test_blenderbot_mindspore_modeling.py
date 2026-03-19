"""Blenderbot MindSpore modeling tests (includes config tests)"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
from configuration_blenderbot import BlenderbotConfig
from modeling_blenderbot import BlenderbotModel

# Config Tests
@pytest.mark.mindspore
def test_blenderbot_mindspore_config_default():
    config = BlenderbotConfig()
    assert config.vocab_size == 8008
    assert config.d_model == 2560

@pytest.mark.mindspore
def test_blenderbot_mindspore_config_custom():
    config = BlenderbotConfig(vocab_size=1000, d_model=512)
    assert config.vocab_size == 1000

# Modeling Tests
@pytest.mark.mindspore
def test_blenderbot_mindspore_model_forward():
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    config = BlenderbotConfig(
        vocab_size=50,
        d_model=64,
        encoder_layers=1,
        encoder_attention_heads=4,
        encoder_ffn_dim=256,
        max_position_embeddings=32,
        dropout=0.0,
    )
    model = BlenderbotModel(config)
    model.set_train(False)
    
    input_ids = mindspore.Tensor([[1, 2, 3, 4]], dtype=mindspore.int32)
    outputs = model(input_ids)
    
    assert outputs.logits.shape[0] == 1
    assert outputs.logits.shape[1] == 4
