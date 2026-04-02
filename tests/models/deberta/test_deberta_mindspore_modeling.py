"""DeBERTa MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_deberta import DebertaConfig
from modeling_deberta import DebertaModel

@pytest.mark.mindspore
def test_mindspore_deberta_config_default():
    """Test DebertaConfig defaults in MindSpore"""
    config = DebertaConfig()
    assert config.vocab_size == 50265
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12

@pytest.mark.mindspore
def test_mindspore_deberta_model_forward():
    """Test DeBERTaModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = DebertaConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
    )
    model = DebertaModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, config.hidden_size)
