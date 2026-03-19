"""Bros MindSpore modeling tests (includes config tests)"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
from configuration_bros import BrosConfig
from modeling_bros import BrosModel, BrosForTokenClassification

# Config Tests
@pytest.mark.mindspore
def test_bros_mindspore_config_default():
    config = BrosConfig()
    assert config.vocab_size == 30522
    assert config.hidden_size == 768
    assert config.dim_bbox == 8

@pytest.mark.mindspore
def test_bros_mindspore_config_custom():
    config = BrosConfig(vocab_size=1000, hidden_size=256)
    assert config.vocab_size == 1000
    assert config.hidden_size == 256

# Modeling Tests
@pytest.mark.mindspore
def test_bros_mindspore_model_forward():
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    config = BrosConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        hidden_dropout_prob=0.0,
    )
    model = BrosModel(config)
    model.set_train(False)
    input_ids = mindspore.Tensor([[1, 2, 3, 4]], dtype=mindspore.int32)
    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape[0] == 1
    assert outputs.last_hidden_state.shape[1] == 4

@pytest.mark.mindspore
def test_bros_mindspore_token_classification():
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    config = BrosConfig(vocab_size=50, hidden_size=64, hidden_dropout_prob=0.0)
    model = BrosForTokenClassification(config)
    model.set_train(False)
    input_ids = mindspore.Tensor([[1, 2, 3]], dtype=mindspore.int32)
    logits = model(input_ids)
    assert logits.shape[0] == 1
    assert logits.shape[1] == 3
