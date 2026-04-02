"""ERNIE MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_ernie import ErnieConfig
from modeling_ernie import ErnieModel

@pytest.mark.mindspore
def test_mindspore_ernie_config_default():
    """Test ErnieConfig defaults in MindSpore"""
    config = ErnieConfig()
    assert config.vocab_size == 30522
    assert config.hidden_size == 768
    assert config.use_task_id == False

@pytest.mark.mindspore
def test_mindspore_ernie_model_forward():
    """Test ErnieModel forward pass in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ErnieConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        max_position_embeddings=32,
    )
    model = ErnieModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

@pytest.mark.mindspore
def test_mindspore_ernie_with_task_type():
    """Test ErnieModel with task type in MindSpore"""
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    
    config = ErnieConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        max_position_embeddings=32,
        use_task_id=True,
        task_type_vocab_size=3,
    )
    model = ErnieModel(config)
    
    # Should have task type embeddings
    assert model.use_task_id == True
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    task_type_ids = mnp.randint(0, config.task_type_vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids, task_type_ids=task_type_ids)
    
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
