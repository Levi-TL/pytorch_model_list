"""Bloom PyTorch vs MindSpore consistency tests"""
import sys
import os

# PyTorch path
pytorch_path = os.path.join(os.path.dirname(__file__), '..', 'decoupling_code')
sys.path.insert(0, os.path.abspath(pytorch_path))

import torch
from configuration_bloom import BloomConfig as PTConfig
from modeling_bloom import BloomForCausalLM as PTModel

# MindSpore path
mindspore_path = os.path.join(os.path.dirname(__file__), '..', 'mindspore_code')
sys.path.insert(0, os.path.abspath(mindspore_path))

import mindspore
from configuration_bloom import BloomConfig as MSConfig
from modeling_bloom import BloomForCausalLM as MSModel

import pytest

@pytest.mark.consistency
def test_bloom_config_consistency():
    pt_config = PTConfig(vocab_size=100, hidden_size=64, n_layer=2)
    ms_config = MSConfig(vocab_size=100, hidden_size=64, n_layer=2)
    assert pt_config.vocab_size == ms_config.vocab_size
    assert pt_config.hidden_size == ms_config.hidden_size

@pytest.mark.consistency
def test_bloom_model_consistency():
    torch.manual_seed(42)
    mindspore.set_seed(42)
    
    config_dict = {"vocab_size": 50, "hidden_size": 64, "n_layer": 1, "n_head": 4}
    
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
    
    assert pt_out.logits.shape == tuple(ms_out.logits.shape)
