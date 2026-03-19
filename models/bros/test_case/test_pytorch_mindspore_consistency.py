"""Bros PyTorch vs MindSpore consistency tests"""
import sys
import os

# PyTorch path
pytorch_path = os.path.join(os.path.dirname(__file__), '..', 'decoupling_code')
sys.path.insert(0, os.path.abspath(pytorch_path))

import torch
from configuration_bros import BrosConfig as PTConfig
from modeling_bros import BrosModel as PTModel

# MindSpore path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(mindspore_path))

import mindspore
from configuration_bros import BrosConfig as MSConfig
from modeling_bros import BrosModel as MSModel

import pytest

@pytest.mark.consistency
def test_bros_config_consistency():
    pt_config = PTConfig(vocab_size=100, hidden_size=64, num_hidden_layers=2)
    ms_config = MSConfig(vocab_size=100, hidden_size=64, num_hidden_layers=2)
    assert pt_config.vocab_size == ms_config.vocab_size
    assert pt_config.hidden_size == ms_config.hidden_size
    assert pt_config.num_hidden_layers == ms_config.num_hidden_layers

@pytest.mark.consistency
def test_bros_model_consistency():
    torch.manual_seed(42)
    mindspore.set_seed(42)
    
    config_dict = {
        "vocab_size": 50,
        "hidden_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "max_position_embeddings": 32,
        "hidden_dropout_prob": 0.0,
    }
    
    pt_config = PTConfig(**config_dict)
    ms_config = MSConfig(**config_dict)
    
    pt_model = PTModel(pt_config)
    ms_model = MSModel(ms_config)
    
    pt_model.eval()
    ms_model.set_train(False)
    
    input_ids = torch.randint(0, 50, (1, 4))
    ms_input = mindspore.Tensor(input_ids.numpy(), dtype=mindspore.int32)
    
    with torch.no_grad():
        pt_out = pt_model(input_ids)
    
    ms_out = ms_model(ms_input)
    
    assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
