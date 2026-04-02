"""ConvNeXT PyTorch vs MindSpore consistency tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

from configuration_convnext import ConvNextConfig as PTConvNextConfig
from modeling_convnext import ConvNextModel as PTConvNextModel

from configuration_convnext import ConvNextConfig as MSConvNextConfig
from modeling_convnext import ConvNextModel as MSConvNextModel

def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model"""
    pt_state = pt_model.state_dict()
    
    for name, param in ms_model.get_parameters():
        pt_name = name.replace('.', '_')
        
        if name in pt_state:
            pt_tensor = pt_state[name]
        elif pt_name in pt_state:
            pt_tensor = pt_state[pt_name]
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
def test_convnext_embedding_consistency():
    """Compare ConvNext embedding outputs"""
    set_seed(42)
    
    pt_config = PTConvNextConfig(
        num_channels=3,
        patch_size=4,
        image_size=64,
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
    )
    ms_config = MSConvNextConfig(
        num_channels=3,
        patch_size=4,
        image_size=64,
        hidden_sizes=[16, 32, 64, 128],
        depths=[1, 1, 1, 1],
    )
    
    pt_model = PTConvNextModel(pt_config)
    ms_model = MSConvNextModel(ms_config)
    
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size = 2
    pixel_values_np = np.random.randn(batch_size, 3, 64, 64).astype(np.float32)
    
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(pixel_values_np)
        pt_outputs = pt_model(pt_input)
        pt_pooled = pt_outputs.pooler_output.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(pixel_values_np, dtype=mindspore.float32)
    ms_outputs = ms_model(ms_input)
    ms_pooled = ms_outputs.pooler_output.asnumpy()
    
    assert pt_pooled.shape == ms_pooled.shape
    np.testing.assert_allclose(pt_pooled, ms_pooled, rtol=1e-4, atol=1e-4)
