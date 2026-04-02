"""Arcee PyTorch-MindSpore consistency tests.

Verify that both implementations produce identical outputs when given identical
weights and inputs by copying PyTorch weights to MindSpore model.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.consistency

import torch
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_arcee import ArceeConfig as PTConfig
from mindspore_code.configuration_arcee import ArceeConfig as MSConfig
from decoupling_code import modeling_arcee as pt_modeling
from mindspore_code import modeling_arcee as ms_modeling


RANDOM_SEED = 42
RTOL = 1e-4
ATOL = 1e-4


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.

    This ensures both models have identical initial weights.
    """
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()

    # Get MindSpore parameters
    ms_params = {}
    for param_tuple in ms_model.get_parameters(expand=True):
        # get_parameters returns tuples of (name, param)
        if isinstance(param_tuple, tuple) and len(param_tuple) == 2:
            name, param = param_tuple
            ms_params[name] = param
        else:
            # If it returns just the parameter, use its name attribute
            param = param_tuple
            ms_params[param.name] = param

    # Copy weights
    for pt_name, pt_tensor in pt_state_dict.items():
        # Name mapping: PyTorch uses '.' separator, MindSpore uses '_'
        ms_name = pt_name.replace(".", "_")

        if ms_name in ms_params:
            # Convert PyTorch tensor to numpy, then to MindSpore Tensor
            pt_numpy = pt_tensor.detach().numpy()
            ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
        else:
            # Try original name as fallback
            if pt_name in ms_params:
                pt_numpy = pt_tensor.detach().numpy()
                ms_params[pt_name].set_data(mindspore.Tensor(pt_numpy))
            else:
                print(f"Warning: {ms_name} (from {pt_name}) not found in MindSpore model")


def assert_allclose(pt_tensor, ms_tensor, rtol=RTOL, atol=ATOL, msg=""):
    """Compare PyTorch and MindSpore tensors numerically."""
    pt_np = pt_tensor.detach().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor

    assert pt_np.shape == ms_np.shape, f"Shape mismatch: {pt_np.shape} vs {ms_np.shape}"

    allclose = np.allclose(pt_np, ms_np, rtol=rtol, atol=atol)
    if not allclose:
        max_diff = np.max(np.abs(pt_np - ms_np))
        mean_diff = np.mean(np.abs(pt_np - ms_np))
        print(f"Max diff: {max_diff}, Mean diff: {mean_diff}")

    assert allclose, f"Values differ (rtol={rtol}, atol={atol}): {msg}"


class TestArceeModelConsistency:
    """Consistency tests for ArceeModel comparing PyTorch and MindSpore outputs."""

    def test_arcee_model_output_consistency_with_copied_weights(self):
        """Verify outputs match when weights and inputs are identical."""
        # Same config
        pt_config = PTConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        ms_config = MSConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        # Step 1: Create PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.ArceeModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model (no seed needed, will copy weights)
        ms_model = ms_modeling.ArceeModel(ms_config)

        # Step 3: Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Step 4: Generate input in PyTorch
        torch.manual_seed(123)  # Different seed for input
        batch_size, seq_len = 2, 16
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))

        # Step 5: Convert input to MindSpore
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Step 6: Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids)

        # Step 7: Compare outputs
        assert_allclose(
            pt_out.last_hidden_state,
            ms_out.last_hidden_state,
            rtol=1e-3,
            atol=1e-3,
            msg="ArceeModel last_hidden_state mismatch"
        )


class TestArceeForCausalLMConsistency:
    """Consistency tests for ArceeForCausalLM comparing PyTorch and MindSpore outputs."""

    def test_arcee_for_causal_lm_output_consistency_with_copied_weights(self):
        """Verify outputs match when weights and inputs are identical."""
        # Same config
        pt_config = PTConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        ms_config = MSConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )

        # Step 1: Create PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.ArceeForCausalLM(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model (no seed needed, will copy weights)
        ms_model = ms_modeling.ArceeForCausalLM(ms_config)

        # Step 3: Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Step 4: Generate input in PyTorch
        torch.manual_seed(123)  # Different seed for input
        batch_size, seq_len = 2, 16
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))

        # Step 5: Convert input to MindSpore
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Step 6: Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids)

        # Step 7: Compare outputs
        assert_allclose(
            pt_out.logits,
            ms_out.logits,
            rtol=1e-3,
            atol=1e-3,
            msg="ArceeForCausalLM logits mismatch"
        )
