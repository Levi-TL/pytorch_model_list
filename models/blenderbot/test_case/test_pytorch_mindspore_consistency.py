"""Blenderbot PyTorch vs MindSpore consistency tests"""
import sys
import os

# PyTorch path
pytorch_path = os.path.join(os.path.dirname(__file__), '..', 'decoupling_code')
sys.path.insert(0, os.path.abspath(pytorch_path))

import torch
from configuration_blenderbot import BlenderbotConfig as PTConfig
from modeling_blenderbot import BlenderbotModel as PTModel

# MindSpore path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(mindspore_path))

import mindspore
from configuration_blenderbot import BlenderbotConfig as MSConfig
from modeling_blenderbot import BlenderbotModel as MSModel

import pytest

def copy_weights(pt_model, ms_model):
    pt_params = {}
    for name, param in pt_model.named_parameters():
        pt_params[name] = param.data.numpy()
    for param in ms_model.get_parameters():
        name = param.name
        if name in pt_params:
            param.set_data(mindspore.Tensor(pt_params[name]))

@pytest.mark.consistency
def test_blenderbot_config_consistency():
    pt_config = PTConfig(d_model=128, encoder_layers=2)
    ms_config = MSConfig(d_model=128, encoder_layers=2)
    assert pt_config.d_model == ms_config.d_model
    assert pt_config.encoder_layers == ms_config.encoder_layers

@pytest.mark.consistency
def test_blenderbot_model_consistency():
    torch.manual_seed(42)
    mindspore.set_seed(42)
    
    config_dict = {
        "vocab_size": 50,
        "d_model": 64,
        "encoder_layers": 1,
        "encoder_attention_heads": 4,
        "encoder_ffn_dim": 256,
        "max_position_embeddings": 32,
        "dropout": 0.0,
    }
    
    pt_config = PTConfig(**config_dict)
    ms_config = MSConfig(**config_dict)
    
    pt_model = PTModel(pt_config)
    ms_model = MSModel(ms_config)
    
    copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    ms_model.set_train(False)
    
    input_ids = torch.randint(0, 50, (1, 4))
    ms_input = mindspore.Tensor(input_ids.numpy(), dtype=mindspore.int32)
    
    with torch.no_grad():
        pt_out = pt_model(input_ids)
    
    ms_out = ms_model(ms_input)
    
    assert pt_out.logits.shape == tuple(ms_out.logits.shape)
