"""ELECTRA MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_electra import ElectraConfig
from modeling_electra import ElectraModel

@pytest.mark.mindspore
def test_mindspore_electra_config_default():
    """Test ElectraConfig defaults in MindSpore"""
    config = ElectraConfig()
    assert config.vocab_size == 30522
    assert config.embedding_size == 128
    assert config.hidden_size == 256

@pytest.mark.mindspore
def test_mindspore_electra_model_forward():
    """Test ElectraModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ElectraConfig(
        vocab_size=100,
        embedding_size=32,
        hidden_size=64,
        num_hidden_layers=2,
        max_position_embeddings=32,
    )
    model = ElectraModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_electra_with_projection():
    """Test ElectraModel with embedding projection"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ElectraConfig(
        vocab_size=100,
        embedding_size=32,
        hidden_size=64,  # Different from embedding_size
        num_hidden_layers=2,
        max_position_embeddings=32,
    )
    model = ElectraModel(config)
    
    # Should have projection layer
    assert model.embedding_projection is not None
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
