"""DistilBERT MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_distilbert import DistilBertConfig
from modeling_distilbert import DistilBertModel

@pytest.mark.mindspore
def test_mindspore_distilbert_config_default():
    """Test DistilBertConfig defaults in MindSpore"""
    config = DistilBertConfig()
    assert config.vocab_size == 30522
    assert config.dim == 768
    assert config.n_layers == 6

@pytest.mark.mindspore
def test_mindspore_distilbert_model_forward():
    """Test DistilBertModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = DistilBertConfig(
        vocab_size=100,
        dim=64,
        n_layers=2,
        max_position_embeddings=32,
    )
    model = DistilBertModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.dim)
