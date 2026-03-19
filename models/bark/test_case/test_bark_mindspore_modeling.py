"""Bark MindSpore modeling tests (includes config tests)"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
from configuration_bark import BarkSemanticConfig, BarkCoarseConfig, BarkFineConfig, BarkConfig
from modeling_bark import BarkModel

# Config Tests
@pytest.mark.mindspore
def test_bark_mindspore_config_default():
    config = BarkSemanticConfig()
    assert config.block_size == 1024
    assert config.hidden_size == 768

@pytest.mark.mindspore
def test_bark_mindspore_coarse_config():
    config = BarkCoarseConfig()
    assert config.model_type == "coarse_acoustics"

@pytest.mark.mindspore
def test_bark_mindspore_fine_config():
    config = BarkFineConfig()
    assert config.n_codes_total == 8

# Modeling Tests
@pytest.mark.mindspore
def test_bark_mindspore_model_forward():
    mindspore.set_context(mode=mindspore.GRAPH_MODE)
    config = BarkSemanticConfig(
        block_size=256,
        input_vocab_size=50,
        output_vocab_size=50,
        num_layers=2,
        num_heads=4,
        hidden_size=64,
        dropout=0.0,
    )
    model = BarkModel(config)
    model.set_train(False)
    input_ids = mindspore.Tensor([[1, 2, 3, 4]], dtype=mindspore.int32)
    outputs = model(input_ids)
    assert outputs.logits.shape[0] == 1
    assert outputs.logits.shape[1] == 4
