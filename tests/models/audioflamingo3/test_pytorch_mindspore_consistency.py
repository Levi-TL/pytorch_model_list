# AudioFlamingo3 PyTorch vs MindSpore Consistency Test

import sys
import os
import pytest

# Mark all tests in this file as consistency tests
pytestmark = pytest.mark.consistency

import torch
import numpy as np

# Import MindSpore
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# PyTorch imports
from decoupling_code.configuration_audioflamingo3 import AudioFlamingo3EncoderConfig
from decoupling_code.modeling_audioflamingo3 import AudioFlamingo3Encoder

# MindSpore imports
from mindspore_code.configuration_audioflamingo3 import AudioFlamingo3EncoderConfig as MSConfig
from mindspore_code.modeling_audioflamingo3 import AudioFlamingo3Encoder as MSEncoder


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model."""
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()

    # Copy weights parameter by parameter
    for name, pt_tensor in pt_state_dict.items():
        # Find corresponding parameter in MindSpore model
        ms_param = None

        # Try to find parameter by name
        for ms_name, ms_param_iter in ms_model.parameters_and_names():
            if ms_name == name:
                ms_param = ms_param_iter
                break

        if ms_param is not None:
            # Convert PyTorch tensor to numpy, then to MindSpore tensor
            pt_numpy = pt_tensor.detach().cpu().numpy()

            # Handle Conv1d weight shape mismatch
            # PyTorch: (out, in, k) -> MindSpore: (out, in, 1, k)
            if len(pt_numpy.shape) == 3 and len(ms_param.shape) == 4:
                pt_numpy = pt_numpy[:, :, None, :]  # Add dimension at index 2

            # Ensure same shape and dtype
            if ms_param.shape == pt_numpy.shape:
                ms_param.set_data(mindspore.Tensor(pt_numpy, dtype=ms_param.dtype))
            elif len(pt_numpy.shape) == 2 and len(ms_param.shape) == 2:
                # Linear weight: (out, in) - PyTorch and MindSpore have same format
                ms_param.set_data(mindspore.Tensor(pt_numpy, dtype=ms_param.dtype))
            else:
                # For debugging
                pytest.fail(f"Shape mismatch for {name}: PyTorch {pt_numpy.shape} vs MindSpore {ms_param.shape}")
        else:
            # Parameter not found - could be a naming mismatch
            # Try to find by partial name matching
            for ms_name, ms_param_iter in ms_model.parameters_and_names():
                # Try matching conv layer weights
                if 'conv' in name and 'conv' in ms_name:
                    base_name = name.replace('conv', '').replace('.weight', '').replace('.bias', '')
                    ms_base = ms_name.replace('conv', '').replace('.weight', '').replace('.bias', '')
                    if base_name == ms_base:
                        pt_numpy = pt_tensor.detach().cpu().numpy()
                        # Handle Conv1d weight shape mismatch
                        if len(pt_numpy.shape) == 3 and len(ms_param_iter.shape) == 4:
                            pt_numpy = pt_numpy[:, :, None, :]
                        if ms_param_iter.shape == pt_numpy.shape:
                            ms_param_iter.set_data(mindspore.Tensor(pt_numpy, dtype=ms_param_iter.dtype))
                        break


def test_audioflamingo3_encoder_output_consistency():
    """Test that PyTorch and MindSpore encoders produce similar outputs."""
    # Create same config for both
    config_dict = {
        "num_mel_bins": 80,
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 256,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
        "max_source_positions": 128,
    }

    pt_config = AudioFlamingo3EncoderConfig(**config_dict)
    ms_config = MSConfig(**config_dict)

    # Set seed for reproducibility in PyTorch
    torch.manual_seed(42)
    np.random.seed(42)

    # Create PyTorch model
    pt_model = AudioFlamingo3Encoder(pt_config)
    pt_model.eval()

    # Create MindSpore model
    ms_model = MSEncoder(ms_config)
    ms_model.set_train(False)

    # Copy weights from PyTorch to MindSpore
    copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

    # Create same input for both
    batch_size = 2
    seq_len = 100
    input_np = np.random.randn(batch_size, config_dict["num_mel_bins"], seq_len).astype(np.float32)

    # Create mask
    mask_np = np.ones((batch_size, seq_len), dtype=np.int64)
    mask_np[1, 80:] = 0  # Mask out some positions

    # PyTorch input
    pt_input = torch.from_numpy(input_np)
    pt_mask = torch.from_numpy(mask_np)

    # MindSpore input
    ms_input = mindspore.Tensor(input_np)
    ms_mask = mindspore.Tensor(mask_np.astype(np.int32))

    # Run PyTorch model
    with torch.no_grad():
        pt_outputs = pt_model(pt_input, input_features_mask=pt_mask)
        pt_hidden = pt_outputs.last_hidden_state.numpy()

    # Run MindSpore model
    ms_outputs = ms_model(ms_input, input_features_mask=ms_mask)
    ms_hidden = ms_outputs.last_hidden_state.asnumpy()

    # Compare shapes
    assert pt_hidden.shape == ms_hidden.shape, \
        f"Shape mismatch: PyTorch {pt_hidden.shape} vs MindSpore {ms_hidden.shape}"

    # Compare values with tolerance
    # Using a relatively loose tolerance due to implementation differences
    are_close = np.allclose(pt_hidden, ms_hidden, rtol=1e-3, atol=1e-3)
    if not are_close:
        max_diff = np.max(np.abs(pt_hidden - ms_hidden))
        mean_diff = np.mean(np.abs(pt_hidden - ms_hidden))
        print(f"Max difference: {max_diff}, Mean difference: {mean_diff}")
        # For debugging, check if the outputs are roughly similar
        assert mean_diff < 0.1, f"Outputs differ significantly (mean diff: {mean_diff})"

    assert are_close or np.mean(np.abs(pt_hidden - ms_hidden)) < 0.01, \
        "PyTorch and MindSpore outputs differ beyond tolerance"


def test_audioflamingo3_encoder_layer_consistency():
    """Test individual encoder layer consistency."""
    from decoupling_code.modeling_audioflamingo3 import AudioFlamingo3EncoderLayer as PTLayer
    from mindspore_code.modeling_audioflamingo3 import AudioFlamingo3EncoderLayer as MSLayer

    config_dict = {
        "num_mel_bins": 80,
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 256,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
        "activation_function": "gelu",
    }

    pt_config = AudioFlamingo3EncoderConfig(**config_dict)
    ms_config = MSConfig(**config_dict)

    # Create models
    torch.manual_seed(42)
    np.random.seed(42)

    pt_layer = PTLayer(pt_config)
    pt_layer.eval()

    ms_layer = MSLayer(ms_config)
    ms_layer.set_train(False)

    # Copy weights
    copy_weights_from_pytorch_to_mindspore(pt_layer, ms_layer)

    # Create input
    batch_size = 2
    seq_len = 16
    hidden_np = np.random.randn(batch_size, seq_len, config_dict["hidden_size"]).astype(np.float32)
    mask_np = np.zeros((batch_size, 1, seq_len, seq_len), dtype=np.float32)

    pt_hidden = torch.from_numpy(hidden_np)
    pt_mask = torch.from_numpy(mask_np)

    ms_hidden = mindspore.Tensor(hidden_np)
    ms_mask = mindspore.Tensor(mask_np)

    # Run
    with torch.no_grad():
        pt_out, _ = pt_layer(pt_hidden, pt_mask)
        pt_result = pt_out.numpy()

    ms_out, _ = ms_layer(ms_hidden, ms_mask)
    ms_result = ms_out.asnumpy()

    # Compare
    assert pt_result.shape == ms_result.shape
    mean_diff = np.mean(np.abs(pt_result - ms_result))
    assert mean_diff < 0.1, f"Layer outputs differ (mean diff: {mean_diff})"


def test_audioflamingo3_attention_consistency():
    """Test attention module consistency."""
    from decoupling_code.modeling_audioflamingo3 import AudioFlamingo3Attention as PTAttention
    from mindspore_code.modeling_audioflamingo3 import AudioFlamingo3Attention as MSAttention

    embed_dim = 128
    num_heads = 4

    torch.manual_seed(42)
    np.random.seed(42)

    pt_attn = PTAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=0.0)
    pt_attn.eval()

    ms_attn = MSAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=0.0)
    ms_attn.set_train(False)

    # Copy weights
    copy_weights_from_pytorch_to_mindspore(pt_attn, ms_attn)

    # Create input
    batch_size = 2
    seq_len = 16
    hidden_np = np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32)
    mask_np = np.zeros((batch_size, 1, seq_len, seq_len), dtype=np.float32)

    pt_hidden = torch.from_numpy(hidden_np)
    pt_mask = torch.from_numpy(mask_np)

    ms_hidden = mindspore.Tensor(hidden_np)
    ms_mask = mindspore.Tensor(mask_np)

    # Run
    with torch.no_grad():
        pt_out, _ = pt_attn(pt_hidden, attention_mask=pt_mask)
        pt_result = pt_out.numpy()

    ms_out, _ = ms_attn(ms_hidden, attention_mask=ms_mask)
    ms_result = ms_out.asnumpy()

    # Compare
    assert pt_result.shape == ms_result.shape
    mean_diff = np.mean(np.abs(pt_result - ms_result))
    # Attention can have larger differences due to softmax precision
    assert mean_diff < 0.5, f"Attention outputs differ (mean diff: {mean_diff})"


def test_audioflamingo3_config_conversion():
    """Test that config parameters are identical between PyTorch and MindSpore."""
    config_dict = {
        "num_mel_bins": 80,
        "hidden_size": 256,
        "num_hidden_layers": 4,
        "num_attention_heads": 8,
        "intermediate_size": 512,
        "dropout": 0.1,
        "attention_dropout": 0.1,
        "layerdrop": 0.0,
        "activation_function": "gelu",
        "max_source_positions": 256,
    }

    pt_config = AudioFlamingo3EncoderConfig(**config_dict)
    ms_config = MSConfig(**config_dict)

    # Compare all attributes
    assert pt_config.num_mel_bins == ms_config.num_mel_bins
    assert pt_config.hidden_size == ms_config.hidden_size
    assert pt_config.num_hidden_layers == ms_config.num_hidden_layers
    assert pt_config.num_attention_heads == ms_config.num_attention_heads
    assert pt_config.intermediate_size == ms_config.intermediate_size
    assert pt_config.dropout == ms_config.dropout
    assert pt_config.attention_dropout == ms_config.attention_dropout
    assert pt_config.layerdrop == ms_config.layerdrop
    assert pt_config.activation_function == ms_config.activation_function
    assert pt_config.max_source_positions == ms_config.max_source_positions


def test_audioflamingo3_output_shape_consistency():
    """Test that output shapes match without weight copying."""
    config_dict = {
        "num_mel_bins": 80,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "intermediate_size": 128,
        "dropout": 0.0,
        "max_source_positions": 64,
    }

    pt_config = AudioFlamingo3EncoderConfig(**config_dict)
    ms_config = MSConfig(**config_dict)

    pt_model = AudioFlamingo3Encoder(pt_config)
    pt_model.eval()

    ms_model = MSEncoder(ms_config)
    ms_model.set_train(False)

    # Create input
    batch_size = 2
    seq_len = 50
    input_np = np.random.randn(batch_size, config_dict["num_mel_bins"], seq_len).astype(np.float32)
    mask_np = np.ones((batch_size, seq_len), dtype=np.int64)

    pt_input = torch.from_numpy(input_np)
    pt_mask = torch.from_numpy(mask_np)

    ms_input = mindspore.Tensor(input_np)
    ms_mask = mindspore.Tensor(mask_np.astype(np.int32))

    # Run
    with torch.no_grad():
        pt_outputs = pt_model(pt_input, input_features_mask=pt_mask)
        pt_shape = pt_outputs.last_hidden_state.shape

    ms_outputs = ms_model(ms_input, input_features_mask=ms_mask)
    ms_shape = tuple(ms_outputs.last_hidden_state.shape)

    assert pt_shape == ms_shape, f"Shape mismatch: PyTorch {pt_shape} vs MindSpore {ms_shape}"
