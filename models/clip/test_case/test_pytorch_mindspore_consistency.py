"""CLIP PyTorch vs MindSpore consistency tests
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
from configuration_clip import CLIPConfig as PTCLIPConfig, CLIPTextConfig as PTCLIPTextConfig, CLIPVisionConfig as PTCLIPVisionConfig
from modeling_clip import CLIPModel as PTCLIPModel, CLIPTextModel as PTCLIPTextModel, CLIPVisionModel as PTCLIPVisionModel

# Import MindSpore modules
from configuration_clip import CLIPConfig as MSCLIPConfig, CLIPTextConfig as MSCLIPTextConfig, CLIPVisionConfig as MSCLIPVisionConfig
from modeling_clip import CLIPModel as MSCLIPModel, CLIPTextModel as MSCLIPTextModel, CLIPVisionModel as MSCLIPVisionModel

def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model"""
    pt_state = pt_model.state_dict()
    
    for name, param in ms_model.get_parameters():
        pt_name = name.replace('.', '_')
        
        # Try different naming patterns
        if name in pt_state:
            pt_tensor = pt_state[name]
        elif pt_name in pt_state:
            pt_tensor = pt_state[pt_name]
        elif name.replace('.', '_').replace('text_model_', 'text_model.').replace('vision_model_', 'vision_model.') in pt_state:
            pt_tensor = pt_state[name.replace('.', '_').replace('text_model_', 'text_model.').replace('vision_model_', 'vision_model.')]
        else:
            # Try manual mapping for CLIP
            mappings = {
                'text_model_text_model_embeddings_token_embedding_embedding': 'text_model.text_model.embeddings.token_embedding.weight',
                'text_model_text_model_embeddings_position_embedding_embedding': 'text_model.text_model.embeddings.position_embedding.weight',
                'vision_model_vision_model_embeddings_patch_embedding_weight': 'vision_model.vision_model.embeddings.patch_embedding.weight',
                'vision_model_vision_model_embeddings_class_embedding': 'vision_model.vision_model.embeddings.class_embedding',
                'vision_model_vision_model_embeddings_position_embedding_embedding': 'vision_model.vision_model.embeddings.position_embedding.weight',
                'text_projection_weight': 'text_projection.weight',
                'visual_projection_weight': 'visual_projection.weight',
                'logit_scale': 'logit_scale',
            }
            
            if name in mappings:
                ms_key = mappings[name]
                if ms_key in pt_state:
                    pt_tensor = pt_state[ms_key]
                else:
                    print(f"Warning: Could not find mapping for {name}")
                    continue
            else:
                print(f"Warning: Could not find parameter {name}")
                continue
        
        # Convert PyTorch tensor to MindSpore tensor
        np_tensor = pt_tensor.cpu().detach().numpy()
        
        # Handle shape differences (e.g., Conv2D weight shape)
        if len(np_tensor.shape) == 4 and 'patch_embedding' in name:  # Conv2D weight (out, in, H, W) -> (out, in, H, W)
            pass  # MindSpore and PyTorch have same shape for Conv2D
        elif len(np_tensor.shape) == 2 and 'embedding' in name:  # Embedding weight
            pass
        
        param.set_data(mindspore.Tensor(np_tensor, dtype=param.dtype))
    
    return ms_model

def set_seed(seed=42):
    """Set random seeds for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    mindspore.set_seed(seed)

@pytest.fixture
def pt_text_config():
    """Small text config for PyTorch"""
    return PTCLIPTextConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
    )

@pytest.fixture
def ms_text_config():
    """Small text config for MindSpore"""
    return MSCLIPTextConfig(
        vocab_size=100,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=32,
        attention_dropout=0.0,
    )

@pytest.fixture
def pt_vision_config():
    """Small vision config for PyTorch"""
    return PTCLIPVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=64,
        patch_size=16,
        num_channels=3,
        attention_dropout=0.0,
    )

@pytest.fixture
def ms_vision_config():
    """Small vision config for MindSpore"""
    return MSCLIPVisionConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=64,
        patch_size=16,
        num_channels=3,
        attention_dropout=0.0,
    )

@pytest.mark.consistency
def test_clip_text_model_consistency(pt_text_config, ms_text_config):
    """Compare CLIPTextModel outputs between PyTorch and MindSpore"""
    set_seed(42)
    
    # Create models with same weights
    pt_model = PTCLIPTextModel(pt_text_config)
    ms_model = MSCLIPTextModel(ms_text_config)
    
    # Copy weights
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    # Set same input
    batch_size, seq_len = 2, 10
    input_ids_np = np.random.randint(0, pt_text_config.vocab_size, (batch_size, seq_len))
    
    # PyTorch forward
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(input_ids_np).long()
        pt_outputs = pt_model(pt_input)
        pt_hidden = pt_outputs.last_hidden_state.numpy()
        pt_pooled = pt_outputs.pooler_output.numpy()
    
    # MindSpore forward
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_outputs = ms_model(ms_input)
    ms_hidden = ms_outputs.last_hidden_state.asnumpy()
    ms_pooled = ms_outputs.pooler_output.asnumpy()
    
    # Compare outputs
    assert pt_hidden.shape == ms_hidden.shape, f"Hidden state shape mismatch: {pt_hidden.shape} vs {ms_hidden.shape}"
    assert pt_pooled.shape == ms_pooled.shape, f"Pooled output shape mismatch: {pt_pooled.shape} vs {ms_pooled.shape}"
    
    # Check numerical consistency with tolerance
    np.testing.assert_allclose(pt_hidden, ms_hidden, rtol=1e-4, atol=1e-4,
        err_msg="Hidden state values differ significantly between PyTorch and MindSpore")
    np.testing.assert_allclose(pt_pooled, ms_pooled, rtol=1e-4, atol=1e-4,
        err_msg="Pooled output values differ significantly between PyTorch and MindSpore")

@pytest.mark.consistency
def test_clip_vision_model_consistency(pt_vision_config, ms_vision_config):
    """Compare CLIPVisionModel outputs between PyTorch and MindSpore"""
    set_seed(42)
    
    # Create models with same weights
    pt_model = PTCLIPVisionModel(pt_vision_config)
    ms_model = MSCLIPVisionModel(ms_vision_config)
    
    # Copy weights
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    # Set same input
    batch_size = 2
    pixel_values_np = np.random.randn(batch_size, 3, 64, 64).astype(np.float32)
    
    # PyTorch forward
    pt_model.eval()
    with torch.no_grad():
        pt_input = torch.from_numpy(pixel_values_np)
        pt_outputs = pt_model(pt_input)
        pt_hidden = pt_outputs.last_hidden_state.numpy()
        pt_pooled = pt_outputs.pooler_output.numpy()
    
    # MindSpore forward
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input = mnp.array(pixel_values_np, dtype=mindspore.float32)
    ms_outputs = ms_model(ms_input)
    ms_hidden = ms_outputs.last_hidden_state.asnumpy()
    ms_pooled = ms_outputs.pooler_output.asnumpy()
    
    # Compare outputs
    assert pt_hidden.shape == ms_hidden.shape, f"Hidden state shape mismatch: {pt_hidden.shape} vs {ms_hidden.shape}"
    assert pt_pooled.shape == ms_pooled.shape, f"Pooled output shape mismatch: {pt_pooled.shape} vs {ms_pooled.shape}"
    
    # Check numerical consistency with tolerance
    np.testing.assert_allclose(pt_hidden, ms_hidden, rtol=1e-4, atol=1e-4,
        err_msg="Hidden state values differ significantly between PyTorch and MindSpore")
    np.testing.assert_allclose(pt_pooled, ms_pooled, rtol=1e-4, atol=1e-4,
        err_msg="Pooled output values differ significantly between PyTorch and MindSpore")

@pytest.mark.consistency
def test_clip_model_consistency(pt_text_config, pt_vision_config, ms_text_config, ms_vision_config):
    """Compare CLIPModel outputs between PyTorch and MindSpore"""
    set_seed(42)
    
    # Create configs
    pt_config = PTCLIPConfig(text_config=pt_text_config, vision_config=pt_vision_config, projection_dim=32)
    ms_config = MSCLIPConfig(text_config=ms_text_config, vision_config=ms_vision_config, projection_dim=32)
    
    # Create models with same weights
    pt_model = PTCLIPModel(pt_config)
    ms_model = MSCLIPModel(ms_config)
    
    # Copy weights
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
    
    # Set same inputs
    batch_size = 2
    input_ids_np = np.random.randint(0, pt_text_config.vocab_size, (batch_size, 10))
    pixel_values_np = np.random.randn(batch_size, 3, 64, 64).astype(np.float32)
    
    # PyTorch forward
    pt_model.eval()
    with torch.no_grad():
        pt_input_ids = torch.from_numpy(input_ids_np).long()
        pt_pixel_values = torch.from_numpy(pixel_values_np)
        pt_outputs = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)
        pt_text_embeds = pt_outputs.text_embeds.numpy()
        pt_image_embeds = pt_outputs.image_embeds.numpy()
        pt_logits_img = pt_outputs.logits_per_image.numpy()
        pt_logits_txt = pt_outputs.logits_per_text.numpy()
    
    # MindSpore forward
    mindspore.context.set_context(mode=mindspore.context.GRAPH_MODE, device_target="CPU")
    ms_input_ids = mnp.array(input_ids_np, dtype=mindspore.int32)
    ms_pixel_values = mnp.array(pixel_values_np, dtype=mindspore.float32)
    ms_outputs = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)
    ms_text_embeds = ms_outputs.text_embeds.asnumpy()
    ms_image_embeds = ms_outputs.image_embeds.asnumpy()
    ms_logits_img = ms_outputs.logits_per_image.asnumpy()
    ms_logits_txt = ms_outputs.logits_per_text.asnumpy()
    
    # Compare outputs
    assert pt_text_embeds.shape == ms_text_embeds.shape
    assert pt_image_embeds.shape == ms_image_embeds.shape
    assert pt_logits_img.shape == ms_logits_img.shape
    assert pt_logits_txt.shape == ms_logits_txt.shape
    
    # Check numerical consistency with tolerance
    np.testing.assert_allclose(pt_text_embeds, ms_text_embeds, rtol=1e-4, atol=1e-4,
        err_msg="Text embeddings differ significantly between PyTorch and MindSpore")
    np.testing.assert_allclose(pt_image_embeds, ms_image_embeds, rtol=1e-4, atol=1e-4,
        err_msg="Image embeddings differ significantly between PyTorch and MindSpore")
    np.testing.assert_allclose(pt_logits_img, ms_logits_img, rtol=1e-4, atol=1e-4,
        err_msg="Logits per image differ significantly between PyTorch and MindSpore")
    np.testing.assert_allclose(pt_logits_txt, ms_logits_txt, rtol=1e-4, atol=1e-4,
        err_msg="Logits per text differ significantly between PyTorch and MindSpore")
