# BART PyTorch-MindSpore consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

import numpy as np
import torch
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_bart import BartConfig as PTConfig
from mindspore_code.configuration_bart import BartConfig as MSConfig
from decoupling_code import modeling_bart as pt_modeling
from mindspore_code import modeling_bart as ms_modeling


RANDOM_SEED = 42
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_mindspore_seed(seed=RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.

    This ensures both models have identical initial weights.
    """
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()

    # Get MindSpore parameters
    ms_params = {}
    for param in ms_model.get_parameters(expand=True):
        ms_params[param.name] = param

    # Copy weights
    for pt_name, pt_tensor in pt_state_dict.items():
        # MindSpore uses the same '.' separator as PyTorch
        ms_name = pt_name

        if ms_name in ms_params:
            # Convert PyTorch tensor to numpy, then to MindSpore Parameter
            pt_numpy = pt_tensor.detach().numpy()
            ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
        else:
            print(f"Warning: {ms_name} not found in MindSpore model")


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


class TestBartEncoderConsistency:
    """Consistency tests for BartEncoder."""

    def test_bart_encoder_output_consistency(self):
        """Verify BartEncoder outputs match between PyTorch and MindSpore."""
        pt_config = PTConfig(
            d_model=256,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        ms_config = MSConfig(
            d_model=256,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )

        # Create models
        set_torch_seed()
        pt_model = pt_modeling.BartEncoder(pt_config)
        pt_model.eval()

        ms_model = ms_modeling.BartEncoder(ms_config)

        # Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Create same input
        batch_size, seq_len = 2, 16
        torch.manual_seed(123)
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids)

        # Compare outputs
        assert_allclose(pt_out[0], ms_out[0], msg="BartEncoder output")


class TestBartDecoderConsistency:
    """Consistency tests for BartDecoder."""

    def test_bart_decoder_output_consistency(self):
        """Verify BartDecoder outputs match between PyTorch and MindSpore."""
        pt_config = PTConfig(
            d_model=256,
            decoder_layers=2,
            decoder_attention_heads=4,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        ms_config = MSConfig(
            d_model=256,
            decoder_layers=2,
            decoder_attention_heads=4,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )

        # Create models
        set_torch_seed()
        pt_model = pt_modeling.BartDecoder(pt_config)
        pt_model.eval()

        ms_model = ms_modeling.BartDecoder(ms_config)

        # Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Create same input
        batch_size, seq_len = 2, 16
        torch.manual_seed(123)
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids)

        # Compare outputs
        assert_allclose(pt_out[0], ms_out[0], msg="BartDecoder output")


class TestBartModelConsistency:
    """Consistency tests for BartModel."""

    def test_bart_model_output_consistency(self):
        """Verify BartModel outputs match between PyTorch and MindSpore."""
        pt_config = PTConfig(
            d_model=256,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=512,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        ms_config = MSConfig(
            d_model=256,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=512,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )

        # Create models
        set_torch_seed()
        pt_model = pt_modeling.BartModel(pt_config)
        pt_model.eval()

        ms_model = ms_modeling.BartModel(ms_config)

        # Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Create same input
        batch_size, seq_len = 2, 16
        torch.manual_seed(123)
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        pt_decoder_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
        ms_decoder_input_ids = mindspore.Tensor(pt_decoder_input_ids.numpy().astype(np.int32))

        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids, decoder_input_ids=pt_decoder_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids, decoder_input_ids=ms_decoder_input_ids)

        # Compare outputs
        assert_allclose(pt_out.last_hidden_state, ms_out.last_hidden_state, msg="BartModel last_hidden_state")


class TestBartForConditionalGenerationConsistency:
    """Consistency tests for BartForConditionalGeneration."""

    def test_bart_for_conditional_generation_output_consistency(self):
        """Verify BartForConditionalGeneration outputs match between PyTorch and MindSpore."""
        pt_config = PTConfig(
            d_model=256,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=512,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        ms_config = MSConfig(
            d_model=256,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=512,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )

        # Create models
        set_torch_seed()
        pt_model = pt_modeling.BartForConditionalGeneration(pt_config)
        pt_model.eval()

        ms_model = ms_modeling.BartForConditionalGeneration(ms_config)

        # Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        # Create same input
        batch_size, seq_len = 2, 16
        torch.manual_seed(123)
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        pt_decoder_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
        ms_decoder_input_ids = mindspore.Tensor(pt_decoder_input_ids.numpy().astype(np.int32))

        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids, decoder_input_ids=pt_decoder_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids, decoder_input_ids=ms_decoder_input_ids)

        # Compare outputs
        assert_allclose(pt_out.logits, ms_out.logits, msg="BartForConditionalGeneration logits")
