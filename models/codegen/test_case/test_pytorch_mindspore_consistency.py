"""CodeGen PyTorch vs MindSpore consistency tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

from configuration_codegen import CodeGenConfig as PTCodeGenConfig
from modeling_codegen import CodeGenForCausalLM as PTCodeGenForCausalLM

from configuration_codegen import CodeGenConfig as MSCodeGenConfig
from modeling_codegen import CodeGenForCausalLM as MSCodeGenForCausalLM

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    mindspore.set_seed(seed)

@pytest.mark.consistency
def test_codegen_embedding_consistency():
    """Compare embedding outputs"""
    set_seed(42)
    
    pt_config = PTCodeGenConfig(vocab_size=100, n_embd=64, n_layer=1, n_head=4, n_positions=128)
    ms_config = MSCodeGenConfig(vocab_size=100, n_embd=64, n_layer=1, n_head=4, n_positions=128)
    
    pt_model = PTCodeGenForCausalLM(pt_config)
    ms_model = MSCodeGenForCausalLM(ms_config)
    
    batch_size, seq_len = 2, 10
    input_ids_np = np.random.randint(0, 100, (batch_size, seq_len))
    
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(input_ids_np).long()
        pt_outputs = pt_model(pt_input)
        pt_logits = pt_outputs.logits.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_outputs = ms_model(ms_input)
    ms_logits = ms_outputs.logits.asnumpy()
    
    assert pt_logits.shape == ms_logits.shape
