"""CLIPSeg PyTorch vs MindSpore consistency tests"""
import sys
import os

# Add both decoupling_code and mindspore_code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

# Import PyTorch modules
from configuration_clipseg import CLIPSegConfig as PTCLIPSegConfig, CLIPSegTextConfig as PTCLIPSegTextConfig, CLIPSegVisionConfig as PTCLIPSegVisionConfig
from modeling_clipseg import CLIPSegModel as PTCLIPSegModel, CLIPSegTextModel as PTCLIPSegTextModel, CLIPSegVisionModel as PTCLIPSegVisionModel

# Import MindSpore modules
from configuration_clipseg import CLIPSegConfig as MSCLIPSegConfig, CLIPSegTextConfig as MSCLIPSegTextConfig, CLIPSegVisionConfig as MSCLIPSegVisionConfig
from modeling_clipseg import CLIPSegModel as MSCLIPSegModel, CLIPSegTextModel as MSCLIPSegTextModel, CLIPSegVisionModel as MSCLIPSegVisionModel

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
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    mindspore.set_seed(seed)

@pytest.fixture
def pt_text_config():
    return PTCLIPSegTextConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, attention_dropout=0.0,
    )

@pytest.fixture
def ms_text_config():
    return MSCLIPSegTextConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, attention_dropout=0.0,
    )

@pytest.fixture
def pt_vision_config():
    return PTCLIPSegVisionConfig(
        hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        image_size=64, patch_size=16, num_channels=3,
        attention_dropout=0.0,
    )

@pytest.fixture
def ms_vision_config():
    return MSCLIPSegVisionConfig(
        hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        image_size=64, patch_size=16, num_channels=3,
        attention_dropout=0.0,
    )

@pytest.mark.consistency
def test_clipseg_text_model_consistency(pt_text_config, ms_text_config):
    """Compare CLIPSegTextModel outputs"""
    set_seed(42)
    pt_model = PTCLIPSegTextModel(pt_text_config)
    ms_model = MSCLIPSegTextModel(ms_text_config)
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size, seq_len = 2, 10
    input_ids_np = np.random.randint(0, pt_text_config.vocab_size, (batch_size, seq_len))
    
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

@pytest.mark.consistency
def test_clipseg_model_consistency(pt_text_config, pt_vision_config, ms_text_config, ms_vision_config):
    """Compare CLIPSegModel outputs"""
    set_seed(42)
    pt_config = PTCLIPSegConfig(text_config=pt_text_config, vision_config=pt_vision_config, projection_dim=32, reduce_dim=16)
    ms_config = MSCLIPSegConfig(text_config=ms_text_config, vision_config=ms_vision_config, projection_dim=32, reduce_dim=16)
    
    pt_model = PTCLIPSegModel(pt_config)
    ms_model = MSCLIPSegModel(ms_config)
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size = 2
    input_ids_np = np.random.randint(0, pt_text_config.vocab_size, (batch_size, 10))
    pixel_values_np = np.random.randn(batch_size, 3, 64, 64).astype(np.float32)
    
    pt_model.eval()
    with torch.no_grad():
        pt_input_ids = torch.from_numpy(input_ids_np).long()
        pt_pixel_values = torch.from_numpy(pixel_values_np)
        pt_outputs = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values, return_segmentation=True)
        pt_text_embeds = pt_outputs.conditional_embeddings.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input_ids = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_pixel_values = mnp.array(pixel_values_np, dtype=mindspore.float32)
    ms_outputs = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values, return_segmentation=True)
    ms_text_embeds = ms_outputs.conditional_embeddings.asnumpy()
    
    assert pt_text_embeds.shape == ms_text_embeds.shape
    np.testing.assert_allclose(pt_text_embeds, ms_text_embeds, rtol=1e-4, atol=1e-4)
