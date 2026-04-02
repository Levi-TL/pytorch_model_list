"""EfficientNet PyTorch vs MindSpore consistency tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

from configuration_efficientnet import EfficientNetConfig as PTEfficientNetConfig
from modeling_efficientnet import EfficientNetModel as PTEfficientNetModel

from configuration_efficientnet import EfficientNetConfig as MSEfficientNetConfig
from modeling_efficientnet import EfficientNetModel as MSEfficientNetModel

def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model"""
    pt_state = pt_model.state_dict()
    
    for name, param in ms_model.get_parameters():
        if name == "stem.weight" and "stem.conv.weight" in pt_state:
            pt_tensor = pt_state["stem.conv.weight"]
        elif name == "stem.bias" and "stem.conv.bias" in pt_state:
            pt_tensor = pt_state["stem.conv.bias"]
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
def test_efficientnet_stem_consistency():
    """Compare EfficientNet stem outputs"""
    set_seed(42)
    
    pt_config = PTEfficientNetConfig(
        num_channels=3,
        image_size=64,
        hidden_dim=128,
    )
    ms_config = MSEfficientNetConfig(
        num_channels=3,
        image_size=64,
        hidden_dim=128,
    )
    
    pt_model = PTEfficientNetModel(pt_config)
    ms_model = MSEfficientNetModel(ms_config)
    
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size = 2
    pixel_values_np = np.random.randn(batch_size, 3, 64, 64).astype(np.float32)
    
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(pixel_values_np)
        pt_outputs = pt_model(pt_input)
        pt_hidden = pt_outputs.last_hidden_state.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(pixel_values_np, dtype=mindspore.float32)
    ms_outputs = ms_model(ms_input)
    ms_hidden = ms_outputs.last_hidden_state.asnumpy()
    
    assert pt_hidden.shape == ms_hidden.shape
    np.testing.assert_allclose(pt_hidden, ms_hidden, rtol=1e-4, atol=1e-4)
