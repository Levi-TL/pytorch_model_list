"""CLVP PyTorch vs MindSpore consistency tests"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

import pytest
import numpy as np
import torch
import mindspore
import mindspore.numpy as mnp

from configuration_clvp import ClvpEncoderConfig as PTClvpEncoderConfig, ClvpConfig as PTClvpConfig
from modeling_clvp import ClvpModel as PTClvpModel

from configuration_clvp import ClvpEncoderConfig as MSClvpEncoderConfig, ClvpConfig as MSClvpConfig
from modeling_clvp import ClvpModel as MSClvpModel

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
def test_clvp_encoder_consistency():
    """Compare ClvpEncoder outputs"""
    set_seed(42)
    
    pt_config = PTClvpEncoderConfig(
        vocab_size=50, hidden_size=64, projection_dim=32,
        num_hidden_layers=1, num_attention_heads=4,
        attention_dropout=0.0, dropout=0.0,
    )
    ms_config = MSClvpEncoderConfig(
        vocab_size=50, hidden_size=64, projection_dim=32,
        num_hidden_layers=1, num_attention_heads=4,
        attention_dropout=0.0, dropout=0.0,
    )
    
    from modeling_clvp import ClvpEncoder as PTClvpEncoder
    from modeling_clvp import ClvpEncoder as MSClvpEncoder
    
    pt_model = PTClvpEncoder(pt_config)
    ms_model = MSClvpEncoder(ms_config)
    
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size, seq_len = 2, 10
    input_ids_np = np.random.randint(0, 50, (batch_size, seq_len))
    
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
    np.testing.assert_allclose(pt_pooled, ms_pooled, rtol=1e-4, atol=1e-4)

@pytest.mark.consistency
def test_clvp_model_consistency():
    """Compare ClvpModel outputs"""
    set_seed(42)
    
    encoder_config_pt = PTClvpEncoderConfig(
        vocab_size=50, hidden_size=64, projection_dim=32,
        num_hidden_layers=1, num_attention_heads=4,
        attention_dropout=0.0, dropout=0.0,
    )
    encoder_config_ms = MSClvpEncoderConfig(
        vocab_size=50, hidden_size=64, projection_dim=32,
        num_hidden_layers=1, num_attention_heads=4,
        attention_dropout=0.0, dropout=0.0,
    )
    
    pt_config = PTClvpConfig(text_config=encoder_config_pt, speech_config=encoder_config_pt, projection_dim=32)
    ms_config = MSClvpConfig(text_config=encoder_config_ms, speech_config=encoder_config_ms, projection_dim=32)
    
    pt_model = PTClvpModel(pt_config)
    ms_model = MSClvpModel(ms_config)
    
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size = 2
    input_ids_np = np.random.randint(0, 50, (batch_size, 10))
    speech_ids_np = np.random.randint(0, 50, (batch_size, 10))
    
    pt_model.eval()
    with torch.no_grad():
        pt_input_ids = torch.from_numpy(input_ids_np).long()
        pt_speech_ids = torch.from_numpy(speech_ids_np).long()
        pt_outputs = pt_model(input_ids=pt_input_ids, speech_ids=pt_speech_ids)
        pt_text_embeds = pt_outputs.text_embeds.numpy()
        pt_speech_embeds = pt_outputs.speech_embeds.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input_ids = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_speech_ids = mnp.array(speech_ids_np, dtype=mindspore.int32)
    ms_outputs = ms_model(input_ids=ms_input_ids, speech_ids=ms_speech_ids)
    ms_text_embeds = ms_outputs.text_embeds.asnumpy()
    ms_speech_embeds = ms_outputs.speech_embeds.asnumpy()
    
    assert pt_text_embeds.shape == ms_text_embeds.shape
    assert pt_speech_embeds.shape == ms_speech_embeds.shape
    np.testing.assert_allclose(pt_text_embeds, ms_text_embeds, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pt_speech_embeds, ms_speech_embeds, rtol=1e-4, atol=1e-4)
