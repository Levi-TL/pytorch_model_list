"""CodeGen MindSpore modeling tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import mindspore
import mindspore.numpy as mnp
from configuration_codegen import CodeGenConfig
from modeling_codegen import CodeGenModel, CodeGenForCausalLM

@pytest.mark.mindspore
def test_mindspore_codegen_config_default():
    config = CodeGenConfig()
    assert config.vocab_size == 50400
    assert config.n_embd == 4096

@pytest.mark.mindspore
def test_mindspore_codegen_model_forward():
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    config = CodeGenConfig(vocab_size=100, n_embd=64, n_layer=1, n_head=4, n_positions=128)
    model = CodeGenModel(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.n_embd)

@pytest.mark.mindspore
def test_mindspore_codegen_causal_lm_forward():
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    config = CodeGenConfig(vocab_size=100, n_embd=64, n_layer=1, n_head=4, n_positions=128)
    model = CodeGenForCausalLM(config)
    
    batch_size, seq_len = 2, 10
    input_ids = mnp.randint(0, config.vocab_size, (batch_size, seq_len), dtype=mindspore.int32)
    
    outputs = model(input_ids)
    assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
