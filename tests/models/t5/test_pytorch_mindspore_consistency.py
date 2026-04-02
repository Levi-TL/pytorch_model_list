"""T5 PyTorch vs MindSpore consistency tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

from configuration_t5 import T5Config as PTT5Config
from modeling_t5 import T5Model as PTT5Model

from configuration_t5 import T5Config as MST5Config
from modeling_t5 import T5Model as MST5Model

def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model"""
    pt_state = pt_model.state_dict()
    
    for name, param in ms_model.get_parameters():
        if name == "shared.embedding_table":
            if "shared.weight" in pt_state:
                pt_tensor = pt_state["shared.weight"]
            else:
                print(f"Warning: Could not find shared weight")
                continue
        elif name in pt_state:
            pt_tensor = pt_state[name]
        else:
            print(f"Warning: Could not find parameter {name}")
            continue
        
        np_tensor = pt_tensor.cpu().detach().numpy()
        param.set_data(mindspore.Tensor(np_tensor, dtype=param.dtype))
    
    return ms_model

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    mindspore.set_seed(seed)

@pytest.mark.consistency
def test_t5_embedding_consistency():
    """Compare T5 embedding outputs"""
    set_seed(42)
    
    pt_config = PTT5Config(
        vocab_size=100,
        d_model=64,
        num_layers=2,
    )
    ms_config = MST5Config(
        vocab_size=100,
        d_model=64,
        num_layers=2,
    )
    
    pt_model = PTT5Model(pt_config)
    ms_model = MST5Model(ms_config)
    
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size, seq_len = 2, 10
    input_ids_np = np.random.randint(0, 100, (batch_size, seq_len))
    decoder_input_ids_np = np.random.randint(0, 100, (batch_size, seq_len))
    
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(input_ids_np).long()
        pt_decoder_input = torch.from_numpy(decoder_input_ids_np).long()
        pt_outputs = pt_model(pt_input, decoder_input_ids=pt_decoder_input)
        pt_hidden = pt_outputs.last_hidden_state.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_decoder_input = mnp.array(decoder_input_ids_np, dtype=mindspore.int32)
    ms_outputs = ms_model(ms_input, decoder_input_ids=ms_decoder_input)
    ms_hidden = ms_outputs.last_hidden_state.asnumpy()
    
    assert pt_hidden.shape == ms_hidden.shape
    np.testing.assert_allclose(pt_hidden, ms_hidden, rtol=1e-4, atol=1e-4)
