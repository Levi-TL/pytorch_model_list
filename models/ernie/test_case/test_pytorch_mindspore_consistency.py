"""ERNIE PyTorch vs MindSpore consistency tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

from configuration_ernie import ErnieConfig as PTErnieConfig
from modeling_ernie import ErnieModel as PTErnieModel

from configuration_ernie import ErnieConfig as MSErnieConfig
from modeling_ernie import ErnieModel as MSErnieModel

def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model"""
    pt_state = pt_model.state_dict()
    
    for name, param in ms_model.get_parameters():
        if name == "word_embeddings.embedding_table":
            if "embeddings.word_embeddings.weight" in pt_state:
                pt_tensor = pt_state["embeddings.word_embeddings.weight"]
            else:
                print(f"Warning: Could not find word_embeddings weight")
                continue
        elif name == "position_embeddings.embedding_table":
            if "embeddings.position_embeddings.weight" in pt_state:
                pt_tensor = pt_state["embeddings.position_embeddings.weight"]
            else:
                print(f"Warning: Could not find position_embeddings weight")
                continue
        elif name == "token_type_embeddings.embedding_table":
            if "embeddings.token_type_embeddings.weight" in pt_state:
                pt_tensor = pt_state["embeddings.token_type_embeddings.weight"]
            else:
                print(f"Warning: Could not find token_type_embeddings weight")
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
def test_ernie_embedding_consistency():
    """Compare ERNIE embedding outputs"""
    set_seed(42)
    
    pt_config = PTErnieConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        max_position_embeddings=32,
    )
    ms_config = MSErnieConfig(
        vocab_size=100,
        hidden_size=64,
        num_hidden_layers=2,
        max_position_embeddings=32,
    )
    
    pt_model = PTErnieModel(pt_config)
    ms_model = MSErnieModel(ms_config)
    
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size, seq_len = 2, 10
    input_ids_np = np.random.randint(0, 100, (batch_size, seq_len))
    
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(input_ids_np).long()
        pt_outputs = pt_model(pt_input)
        pt_hidden = pt_outputs.last_hidden_state.numpy()
        pt_pooled = pt_outputs.pooler_output.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_outputs = ms_model(ms_input)
    ms_hidden = ms_outputs.last_hidden_state.asnumpy()
    ms_pooled = ms_outputs.pooler_output.asnumpy()
    
    assert pt_hidden.shape == ms_hidden.shape
    assert pt_pooled.shape == ms_pooled.shape
    np.testing.assert_allclose(pt_hidden, ms_hidden, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pt_pooled, ms_pooled, rtol=1e-4, atol=1e-4)
