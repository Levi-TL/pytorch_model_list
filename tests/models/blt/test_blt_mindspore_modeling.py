"""BLT MindSpore modeling tests"""
import sys
import os

# Add mindspore_code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
from mindspore import Tensor

mindspore.set_context(mode=mindspore.GRAPH_MODE, device_target="CPU")

from configuration_blt import BltConfig
from modeling_blt import BltModel

@pytest.fixture
def small_config():
    """Small config for testing"""
    return BltConfig(
        vocab_size=64,
        hidden_size=64,
        num_attention_heads=4,
        num_hidden_layers=2,
        intermediate_size=128,
        max_position_embeddings=32,
        dropout=0.0,
    )

@pytest.mark.mindspore
def test_blt_model_forward_mindspore(small_config):
    """Test BltModel forward pass in MindSpore"""
    model = BltModel(small_config)
    model.set_train(False)
    
    batch_size, seq_len = 2, 10
    input_ids = mindspore.numpy.randint(0, small_config.vocab_size, (batch_size, seq_len))
    input_ids = Tensor(input_ids, mindspore.int32)
    
    outputs = model(input_ids)
    
    assert outputs.last_hidden_state is not None
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, small_config.hidden_size)
