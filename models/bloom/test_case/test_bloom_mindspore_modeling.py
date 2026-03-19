"""Bloom MindSpore modeling tests (includes config tests)"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
from configuration_bloom import BloomConfig
from modeling_bloom import BloomModel, BloomForCausalLM

# Config Tests
@pytest.mark.mindspore
def test_bloom_mindspore_config_default():
    config = BloomConfig()
    assert config.vocab_size == 250880
    assert config.hidden_size == 64

@pytest.mark.mindspore
def test_bloom_mindspore_config_custom():
    config = BloomConfig(vocab_size=1000, hidden_size=128)
    assert config.vocab_size == 1000
    assert config.hidden_size == 128

# Modeling Tests
@pytest.mark.mindspore
def test_bloom_mindspore_model_forward():
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    config = BloomConfig(vocab_size=100, hidden_size=64, n_layer=2, n_head=4)
    model = BloomModel(config)
    model.set_train(False)
    input_ids = mindspore.Tensor([[1, 2, 3, 4]], dtype=mindspore.int32)
    outputs = model(input_ids)
    assert outputs.shape[0] == 1
    assert outputs.shape[1] == 4

@pytest.mark.mindspore
def test_bloom_mindspore_causal_lm():
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    config = BloomConfig(vocab_size=50, hidden_size=64, n_layer=1, n_head=4)
    model = BloomForCausalLM(config)
    model.set_train(False)
    input_ids = mindspore.Tensor([[1, 2, 3]], dtype=mindspore.int32)
    outputs = model(input_ids)
    assert outputs.logits.shape[0] == 1
    assert outputs.logits.shape[1] == 3
