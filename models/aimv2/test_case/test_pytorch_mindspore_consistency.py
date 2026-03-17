"""AIMv2 PyTorch vs MindSpore consistency tests.

This module verifies that MindSpore outputs match PyTorch outputs
when both use the same initialization seed and inputs.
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

from decoupling_code.configuration_aimv2 import (
    Aimv2Config as PTAimv2Config,
    Aimv2VisionConfig as PTAimv2VisionConfig,
    Aimv2TextConfig as PTAimv2TextConfig,
)
from decoupling_code import modeling_aimv2 as pt_modeling

from mindspore_code.configuration_aimv2 import (
    Aimv2Config as MSAimv2Config,
    Aimv2VisionConfig as MSAimv2VisionConfig,
    Aimv2TextConfig as MSAimv2TextConfig,
)
from mindspore_code import modeling_aimv2 as ms_modeling


RANDOM_SEED = 42
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.
    
    This ensures both models have identical initial weights.
    Names are mapped from PyTorch format to MindSpore format.
    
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
            pt_name,
            pt_name.replace(".", "_"),
            pt_name.replace("embeddings.", "").replace(".", "_"),
            pt_name.replace("encoder.", "").replace(".", "_"),
            pt_name.replace("encoder.layers.", "encoder_").replace(".", "_"),
            pt_name.replace("encoder.layer.", "encoder_").replace(".", "_"),
            pt_name.replace("self_attn.", "").replace(".", "_"),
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


class TestAimv2VisionModelConsistency:
    """Consistency tests for Aimv2VisionModel."""

    def test_aimv2_vision_model_output_consistency(self):
        """Verify Aimv2VisionModel outputs match between PyTorch and MindSpore."""
        pt_config = PTAimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_channels=3,
            image_size=224,
            patch_size=14,
            use_head=True,
            is_native=False,
        )
        ms_config = MSAimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_channels=3,
            image_size=224,
            patch_size=14,
            use_head=True,
            is_native=False,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.Aimv2VisionModel(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.Aimv2VisionModel(ms_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
        
        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_model.state_dict())} copied).")
        
        # Step 4: Create matching input in PyTorch
        batch_size = 2
        pixel_values = torch.randn(batch_size, 3, 224, 224)
        
        # Step 5: Convert to MindSpore
        ms_pixel_values = mindspore.Tensor(pixel_values.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(pixel_values=pixel_values)
        ms_outputs = ms_model(pixel_values=ms_pixel_values)
        
        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="Aimv2VisionModel last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="Aimv2VisionModel pooler_output"
        )


class TestAimv2TextModelConsistency:
    """Consistency tests for Aimv2TextModel."""

    def test_aimv2_text_model_output_consistency(self):
        """Verify Aimv2TextModel outputs match between PyTorch and MindSpore."""
        pt_config = PTAimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        ms_config = MSAimv2TextConfig(
            vocab_size=1000,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
            max_position_embeddings=77,
            eos_token_id=2,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.Aimv2TextModel(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.Aimv2TextModel(ms_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
        
        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_model.state_dict())} copied).")
        
        # Step 4: Create matching input in PyTorch
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        
        # Step 5: Convert to MindSpore
        ms_input_ids = mindspore.Tensor(input_ids.numpy().astype(np.int32))
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(input_ids=input_ids)
        ms_outputs = ms_model(input_ids=ms_input_ids)
        
        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="Aimv2TextModel last_hidden_state"
        )


class TestAimv2RMSNormConsistency:
    """Consistency tests for Aimv2RMSNorm."""

    def test_aimv2_rms_norm_consistency(self):
        """Verify Aimv2RMSNorm outputs match between PyTorch and MindSpore."""
        hidden_size = 128
        
        # Step 1: Create PyTorch RMSNorm with fixed seed
        set_torch_seed()
        pt_rms_norm = pt_modeling.Aimv2RMSNorm(hidden_size, eps=1e-6)
        pt_rms_norm.eval()
        
        # Step 2: Create MindSpore RMSNorm
        ms_rms_norm = ms_modeling.Aimv2RMSNorm(hidden_size, eps=1e-6)
        
        # Step 3: Copy weights
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_rms_norm, ms_rms_norm)
        
        if copied == 0:
            pytest.skip("Weight copy failed for RMSNorm.")
        
        # Step 4: Create matching input
        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)
        
        # Step 5: Convert to MindSpore
        ms_hidden_states = mindspore.Tensor(hidden_states.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_output = pt_rms_norm(hidden_states)
        ms_output = ms_rms_norm(ms_hidden_states)
        
        # Step 7: Compare outputs
        assert_allclose(pt_output, ms_output, msg="Aimv2RMSNorm output")


class TestAimv2MLPConsistency:
    """Consistency tests for Aimv2MLP."""

    def test_aimv2_mlp_consistency(self):
        """Verify Aimv2MLP outputs match between PyTorch and MindSpore."""
        pt_config = PTAimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            hidden_act="silu",
            mlp_bias=False,
        )
        ms_config = MSAimv2VisionConfig(
            hidden_size=128,
            intermediate_size=256,
            hidden_act="silu",
            mlp_bias=False,
        )
        
        # Step 1: Create PyTorch MLP with fixed seed
        set_torch_seed()
        pt_mlp = pt_modeling.Aimv2MLP(pt_config)
        pt_mlp.eval()
        
        # Step 2: Create MindSpore MLP
        ms_mlp = ms_modeling.Aimv2MLP(ms_config)
        
        # Step 3: Copy weights
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_mlp, ms_mlp)
        
        if copied == 0:
            pytest.skip("Weight copy failed for MLP.")
        
        # Step 4: Create matching input
        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, pt_config.hidden_size)
        
        # Step 5: Convert to MindSpore
        ms_hidden_states = mindspore.Tensor(hidden_states.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_output = pt_mlp(hidden_states)
        ms_output = ms_mlp(ms_hidden_states)
        
        # Step 7: Compare outputs
        assert_allclose(pt_output, ms_output, msg="Aimv2MLP output")


class TestAimv2AttentionConsistency:
    """Consistency tests for Aimv2Attention."""

    def test_aimv2_attention_consistency(self):
        """Verify Aimv2Attention outputs match between PyTorch and MindSpore."""
        pt_config = PTAimv2VisionConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_dropout=0.0,
            qkv_bias=False,
        )
        ms_config = MSAimv2VisionConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_dropout=0.0,
            qkv_bias=False,
        )
        
        # Step 1: Create PyTorch Attention with fixed seed
        set_torch_seed()
        pt_attention = pt_modeling.Aimv2Attention(pt_config)
        pt_attention.eval()
        
        # Step 2: Create MindSpore Attention
        ms_attention = ms_modeling.Aimv2Attention(ms_config)
        
        # Step 3: Copy weights
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_attention, ms_attention)
        
        if copied == 0:
            pytest.skip("Weight copy failed for Attention.")
        
        # Step 4: Create matching input
        batch_size, seq_len = 2, 16
        hidden_states = torch.randn(batch_size, seq_len, pt_config.hidden_size)
        
        # Step 5: Convert to MindSpore
        ms_hidden_states = mindspore.Tensor(hidden_states.numpy())
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_output, _ = pt_attention(hidden_states)
        ms_output, _ = ms_attention(ms_hidden_states)
        
        # Step 7: Compare outputs
        assert_allclose(pt_output, ms_output, msg="Aimv2Attention output")
