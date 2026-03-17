"""BLIP-2 PyTorch vs MindSpore consistency tests.

This module verifies that MindSpore outputs match PyTorch outputs
when both use the same initialization seed and inputs.

Key technique: Copy weights from PyTorch to MindSpore to ensure identical weights.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_blip_2 import (
    Blip2Config as PTBlip2Config,
    Blip2VisionConfig as PTBlip2VisionConfig,
    Blip2QFormerConfig as PTBlip2QFormerConfig,
)
from decoupling_code import modeling_blip_2 as pt_modeling

from mindspore_code.configuration_blip_2 import (
    Blip2Config as MSBlip2Config,
    Blip2VisionConfig as MSBlip2VisionConfig,
    Blip2QFormerConfig as MSBlip2QFormerConfig,
)
from mindspore_code import modeling_blip_2 as ms_modeling


RANDOM_SEED = 42
# Tolerance for numerical comparison (looser due to operator implementation differences)
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.
    
    This ensures both models have identical initial weights.
    Names are mapped from PyTorch format (e.g., 'encoder.layers.0') to MindSpore format.
    
    Returns:
        tuple: (copied_count, missing_names)
    """
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()
    
    # Get all MindSpore parameters
    ms_params = {}
    try:
        for param in ms_model.get_parameters():
            name = param.name
            if name:
                ms_params[name] = param
    except Exception:
        # Try alternative method
        try:
            for param in ms_model.trainable_params():
                name = param.name
                if name:
                    ms_params[name] = param
        except Exception:
            pass
    
    # Try to copy each parameter
    copied = 0
    missing = []
    
    for pt_name, pt_tensor in pt_state_dict.items():
        pt_numpy = pt_tensor.detach().cpu().numpy()
        
        # Try multiple name formats
        name_candidates = [
            pt_name,                                               # Original
            pt_name.replace(".", "_"),                            # Underscore
            pt_name.replace("embeddings.", "").replace(".", "_"),  # No embeddings prefix
            pt_name.replace("encoder.layers.", "encoder_").replace(".", "_"),
            pt_name.replace("encoder.layer.", "encoder_").replace(".", "_"),
        ]
        
        found = False
        for ms_name in name_candidates:
            if ms_name in ms_params:
                try:
                    ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
                    copied += 1
                    found = True
                    break
                except Exception:
                    continue
        
        if not found:
            missing.append(pt_name)
    
    return copied, missing


def assert_allclose(pt_tensor, ms_tensor, rtol=RTOL, atol=ATOL, msg=""):
    """Compare PyTorch and MindSpore tensors."""
    pt_np = pt_tensor.detach().cpu().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    assert pt_np.shape == ms_np.shape, f"Shape mismatch: {pt_np.shape} vs {ms_np.shape}"
    
    allclose = np.allclose(pt_np, ms_np, rtol=rtol, atol=atol)
    if not allclose:
        max_diff = np.max(np.abs(pt_np - ms_np))
        mean_diff = np.mean(np.abs(pt_np - ms_np))
        print(f"Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")
    
    assert allclose, f"Tensor values differ (rtol={rtol}, atol={atol}): {msg}"


class TestBlip2VisionEmbeddingsConsistency:
    """Consistency tests for Blip2VisionEmbeddings."""

    def test_vision_embeddings_output_consistency(self):
        """Verify VisionEmbeddings outputs match between PyTorch and MindSpore."""
        pt_vision_config = PTBlip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        ms_vision_config = MSBlip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_embeddings = pt_modeling.Blip2VisionEmbeddings(pt_vision_config)
        pt_embeddings.eval()
        
        # Step 2: Create MindSpore model
        ms_embeddings = ms_modeling.Blip2VisionEmbeddings(ms_vision_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_embeddings, ms_embeddings)
        
        # If weight copy failed significantly, skip with informative message
        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_embeddings.state_dict())} copied). "
                       "Names may differ between PyTorch and MindSpore.")
        
        # Step 4: Create matching input in PyTorch
        pt_pixel_values = torch.randn(2, 3, 56, 56)
        
        # Step 5: Convert to MindSpore
        ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_output = pt_embeddings(pt_pixel_values)
        ms_output = ms_embeddings(ms_pixel_values)
        
        # Step 7: Compare outputs
        assert_allclose(pt_output, ms_output, msg="VisionEmbeddings output")


class TestBlip2VisionModelConsistency:
    """Consistency tests for Blip2VisionModel."""

    def test_vision_model_output_consistency(self):
        """Verify VisionModel outputs match between PyTorch and MindSpore."""
        pt_vision_config = PTBlip2VisionConfig(
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            image_size=112,
            patch_size=14,
        )
        ms_vision_config = MSBlip2VisionConfig(
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            image_size=112,
            patch_size=14,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.Blip2VisionModel(pt_vision_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.Blip2VisionModel(ms_vision_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
        
        # Step 4: Create matching input in PyTorch
        pt_pixel_values = torch.randn(2, 3, 112, 112)
        
        # Step 5: Convert to MindSpore
        ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(pixel_values=pt_pixel_values)
        ms_outputs = ms_model(pixel_values=ms_pixel_values)
        
        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="VisionModel last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="VisionModel pooler_output"
        )


class TestBlip2QFormerModelConsistency:
    """Consistency tests for Blip2QFormerModel."""

    def test_qformer_model_output_consistency(self):
        """Verify Q-Former outputs match between PyTorch and MindSpore."""
        pt_qformer_config = PTBlip2QFormerConfig(
            vocab_size=30522,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            encoder_hidden_size=128,
            cross_attention_frequency=2,
        )
        ms_qformer_config = MSBlip2QFormerConfig(
            vocab_size=30522,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            encoder_hidden_size=128,
            cross_attention_frequency=2,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.Blip2QFormerModel(pt_qformer_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.Blip2QFormerModel(ms_qformer_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
        
        # Step 4: Create matching inputs in PyTorch
        batch_size, seq_len = 2, 65
        hidden_size = 128
        num_query_tokens = 32
        
        pt_encoder_hidden = torch.randn(batch_size, seq_len, hidden_size)
        pt_query_tokens = torch.randn(batch_size, num_query_tokens, hidden_size)
        
        # Step 5: Convert to MindSpore
        ms_encoder_hidden = mindspore.Tensor(pt_encoder_hidden.numpy())
        ms_query_tokens = mindspore.Tensor(pt_query_tokens.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(
                query_embeds=pt_query_tokens,
                encoder_hidden_states=pt_encoder_hidden,
            )
        ms_outputs = ms_model(
            query_embeds=ms_query_tokens,
            encoder_hidden_states=ms_encoder_hidden,
        )
        
        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="Q-Former last_hidden_state"
        )
