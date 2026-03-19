"""Bark PyTorch vs MindSpore consistency tests"""
import sys
import os
import numpy as np

# PyTorch path
pytorch_path = os.path.join(os.path.dirname(__file__), '..', 'decoupling_code')
sys.path.insert(0, os.path.abspath(pytorch_path))

import torch
from configuration_bark import BarkSemanticConfig as PTConfig
from modeling_bark import BarkModel as PTModel

# MindSpore path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(mindspore_path))

import mindspore
from configuration_bark import BarkSemanticConfig as MSConfig
from modeling_bark import BarkModel as MSModel

import pytest

def copy_weights(pt_model, ms_model):
    """Copy weights from PyTorch to MindSpore"""
    pt_params = {}
    for name, param in pt_model.named_parameters():
        pt_params[name] = param.data.numpy()
    for param in ms_model.get_parameters():
        name = param.name
        if name in pt_params:
            param.set_data(mindspore.Tensor(pt_params[name]))

@pytest.mark.consistency
def test_bark_config_consistency():
    pt_config = PTConfig(hidden_size=64, num_layers=2)
    ms_config = MSConfig(hidden_size=64, num_layers=2)
    assert pt_config.hidden_size == ms_config.hidden_size
    assert pt_config.num_layers == ms_config.num_layers

@pytest.mark.consistency
def test_bark_model_consistency():
    torch.manual_seed(42)
    mindspore.set_seed(42)
    
    config_dict = {
        "block_size": 128,
        "input_vocab_size": 50,
        "output_vocab_size": 50,
        "num_layers": 1,
        "num_heads": 4,
        "hidden_size": 64,
        "dropout": 0.0,
    }
    
    pt_config = PTConfig(**config_dict)
    ms_config = MSConfig(**config_dict)
    
    pt_model = PTModel(pt_config)
    ms_model = MSModel(ms_config)
    
    # Copy weights
    copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    ms_model.set_train(False)
    
    input_ids = torch.randint(0, 50, (1, 4))
    ms_input = mindspore.Tensor(input_ids.numpy(), dtype=mindspore.int32)
    
    with torch.no_grad():
        pt_out = pt_model(input_ids)
    
    ms_out = ms_model(ms_input)
    
    # Compare shapes
    assert pt_out.logits.shape == tuple(ms_out.logits.shape)
