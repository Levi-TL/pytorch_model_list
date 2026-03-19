"""CLAP PyTorch vs MindSpore consistency tests
Compare outputs between PyTorch and MindSpore implementations to identify framework bugs.
"""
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
from configuration_clap import ClapConfig as PTClapConfig, ClapTextConfig as PTClapTextConfig, ClapAudioConfig as PTClapAudioConfig
from modeling_clap import ClapModel as PTClapModel, ClapTextModel as PTClapTextModel, ClapAudioModel as PTClapAudioModel

# Import MindSpore modules
from configuration_clap import ClapConfig as MSClapConfig, ClapTextConfig as MSClapTextConfig, ClapAudioConfig as MSClapAudioConfig
from modeling_clap import ClapModel as MSClapModel, ClapTextModel as MSClapTextModel, ClapAudioModel as MSClapAudioModel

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
    return PTClapTextConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, projection_dim=32,
    )

@pytest.fixture
def ms_text_config():
    return MSClapTextConfig(
        vocab_size=100, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=32, hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0, projection_dim=32,
    )

@pytest.fixture
def pt_audio_config():
    return PTClapAudioConfig(
        hidden_size=64, num_mel_bins=32, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        patch_size=4, attention_dropout=0.0, projection_dim=32,
    )

@pytest.fixture
def ms_audio_config():
    return MSClapAudioConfig(
        hidden_size=64, num_mel_bins=32, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4,
        patch_size=4, attention_dropout=0.0, projection_dim=32,
    )

@pytest.mark.consistency
def test_clap_text_model_consistency(pt_text_config, ms_text_config):
    """Compare ClapTextModel outputs"""
    set_seed(42)
    pt_model = PTClapTextModel(pt_text_config)
    ms_model = MSClapTextModel(ms_text_config)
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
def test_clap_model_consistency(pt_text_config, pt_audio_config, ms_text_config, ms_audio_config):
    """Compare ClapModel outputs"""
    set_seed(42)
    pt_config = PTClapConfig(text_config=pt_text_config, audio_config=pt_audio_config, projection_dim=32)
    ms_config = MSClapConfig(text_config=ms_text_config, audio_config=ms_audio_config, projection_dim=32)
    
    pt_model = PTClapModel(pt_config)
    ms_model = MSClapModel(ms_config)
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    batch_size = 2
    input_ids_np = np.random.randint(0, pt_text_config.vocab_size, (batch_size, 10))
    input_features_np = np.random.randn(batch_size, 1, 64, pt_audio_config.num_mel_bins).astype(np.float32)
    
    pt_model.eval()
    with torch.no_grad():
        pt_input_ids = torch.from_numpy(input_ids_np).long()
        pt_input_features = torch.from_numpy(input_features_np)
        pt_outputs = pt_model(input_ids=pt_input_ids, input_features=pt_input_features)
        pt_text_embeds = pt_outputs.text_embeds.numpy()
        pt_audio_embeds = pt_outputs.audio_embeds.numpy()
    
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input_ids = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_input_features = mnp.array(input_features_np, dtype=mindspore.float32)
    ms_outputs = ms_model(input_ids=ms_input_ids, input_features=ms_input_features)
    ms_text_embeds = ms_outputs.text_embeds.asnumpy()
    ms_audio_embeds = ms_outputs.audio_embeds.asnumpy()
    
    assert pt_text_embeds.shape == ms_text_embeds.shape
    assert pt_audio_embeds.shape == ms_audio_embeds.shape
    np.testing.assert_allclose(pt_text_embeds, ms_text_embeds, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(pt_audio_embeds, ms_audio_embeds, rtol=1e-4, atol=1e-4)
