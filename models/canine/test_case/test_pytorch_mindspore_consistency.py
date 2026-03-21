"""PyTorch vs MindSpore CANINE model consistency tests."""

import sys
import os
import pytest

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")
np = pytest.importorskip("numpy")

pytestmark = pytest.mark.consistency

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_canine import CanineConfig as PTConfig
from mindspore_code.configuration_canine import CanineConfig as MSConfig
from decoupling_code import modeling_canine as pt_modeling
from mindspore_code import modeling_canine as ms_modeling


def copy_weights(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model."""
    pt_state_dict = pt_model.state_dict()
    ms_params = ms_model.get_parameters()
    ms_param_dict = {p.name: p for p in ms_params}

    for pt_name, pt_tensor in pt_state_dict.items():
        # Convert PyTorch parameter name to MindSpore parameter name
        # PyTorch: layer_name.weight, layer_name.bias
        # MindSpore: layer_name.weight, layer_name.bias (similar but with celllist indexing)
        ms_name = pt_name.replace(".", "_")

        if ms_name in ms_param_dict:
            ms_param = ms_param_dict[ms_name]
            ms_param.set_data(mindspore.Tensor(pt_tensor.numpy()))


def test_canine_model_consistency():
    """Test CanineModel consistency between PyTorch and MindSpore."""
    # Use small config for faster testing
    pt_config = PTConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        local_transformer_stride=32,
    )
    ms_config = MSConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        local_transformer_stride=32,
    )

    # Create models
    torch.manual_seed(42)
    pt_model = pt_modeling.CanineModel(pt_config)
    pt_model.eval()

    ms_model = ms_modeling.CanineModel(ms_config)

    # Copy weights from PyTorch to MindSpore
    copy_weights(pt_model, ms_model)

    # Create identical inputs
    batch_size = 2
    seq_length = 32
    pt_input_ids = torch.randint(0, 500, (batch_size, seq_length))
    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

    # Forward pass
    with torch.no_grad():
        pt_outputs = pt_model(pt_input_ids)

    ms_outputs = ms_model(ms_input_ids)

    # Compare outputs
    pt_last_hidden = pt_outputs.last_hidden_state.numpy()
    ms_last_hidden = ms_outputs.last_hidden_state.asnumpy()

    assert pt_last_hidden.shape == ms_last_hidden.shape, \
        f"Shape mismatch: {pt_last_hidden.shape} vs {ms_last_hidden.shape}"

    # Allow some tolerance due to implementation differences
    assert np.allclose(pt_last_hidden, ms_last_hidden, rtol=1e-3, atol=1e-3), \
        "last_hidden_state mismatch between PyTorch and MindSpore"

    # Compare pooler output
    pt_pooler = pt_outputs.pooler_output.numpy()
    ms_pooler = ms_outputs.pooler_output.asnumpy()

    assert pt_pooler.shape == ms_pooler.shape, \
        f"Pooler shape mismatch: {pt_pooler.shape} vs {ms_pooler.shape}"

    assert np.allclose(pt_pooler, ms_pooler, rtol=1e-3, atol=1e-3), \
        "pooler_output mismatch between PyTorch and MindSpore"


def test_canine_sequence_classification_consistency():
    """Test CanineForSequenceClassification consistency."""
    pt_config = PTConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        local_transformer_stride=32,
        num_labels=3,
    )
    ms_config = MSConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        local_transformer_stride=32,
        num_labels=3,
    )

    torch.manual_seed(42)
    pt_model = pt_modeling.CanineForSequenceClassification(pt_config)
    pt_model.eval()

    ms_model = ms_modeling.CanineForSequenceClassification(ms_config)

    # Copy weights
    copy_weights(pt_model, ms_model)

    # Create inputs
    batch_size = 2
    seq_length = 32
    pt_input_ids = torch.randint(0, 500, (batch_size, seq_length))
    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

    # Forward pass
    with torch.no_grad():
        pt_outputs = pt_model(pt_input_ids)

    ms_outputs = ms_model(ms_input_ids)

    # Compare logits
    pt_logits = pt_outputs.logits.numpy()
    ms_logits = ms_outputs.logits.asnumpy()

    assert pt_logits.shape == ms_logits.shape
    assert np.allclose(pt_logits, ms_logits, rtol=1e-3, atol=1e-3)


def test_canine_token_classification_consistency():
    """Test CanineForTokenClassification consistency."""
    pt_config = PTConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        local_transformer_stride=32,
        num_labels=9,
    )
    ms_config = MSConfig(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        local_transformer_stride=32,
        num_labels=9,
    )

    torch.manual_seed(42)
    pt_model = pt_modeling.CanineForTokenClassification(pt_config)
    pt_model.eval()

    ms_model = ms_modeling.CanineForTokenClassification(ms_config)

    # Copy weights
    copy_weights(pt_model, ms_model)

    # Create inputs
    batch_size = 2
    seq_length = 32
    pt_input_ids = torch.randint(0, 500, (batch_size, seq_length))
    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

    # Forward pass
    with torch.no_grad():
        pt_outputs = pt_model(pt_input_ids)

    ms_outputs = ms_model(ms_input_ids)

    # Compare logits
    pt_logits = pt_outputs.logits.numpy()
    ms_logits = ms_outputs.logits.asnumpy()

    assert pt_logits.shape == ms_logits.shape
    assert np.allclose(pt_logits, ms_logits, rtol=1e-3, atol=1e-3)


def test_embeddings_consistency():
    """Test CanineEmbeddings consistency."""
    pt_config = PTConfig(
        hidden_size=64,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        type_vocab_size=8,
    )
    ms_config = MSConfig(
        hidden_size=64,
        num_hash_functions=4,
        num_hash_buckets=512,
        max_position_embeddings=128,
        type_vocab_size=8,
    )

    pt_embeddings = pt_modeling.CanineEmbeddings(pt_config)
    ms_embeddings = ms_modeling.CanineEmbeddings(ms_config)

    # Copy embedding weights
    pt_state_dict = pt_embeddings.state_dict()
    ms_params = ms_embeddings.get_parameters()
    ms_param_dict = {p.name: p for p in ms_params}

    for pt_name, pt_tensor in pt_state_dict.items():
        ms_name = pt_name.replace(".", "_")
        if ms_name in ms_param_dict:
            ms_param_dict[ms_name].set_data(mindspore.Tensor(pt_tensor.numpy()))

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_input_ids = torch.randint(0, 500, (batch_size, seq_length))
    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

    # Forward pass
    pt_output = pt_embeddings(pt_input_ids)
    ms_output = ms_embeddings(ms_input_ids)

    # Compare
    assert pt_output.shape == ms_output.shape
    assert np.allclose(pt_output.detach().numpy(), ms_output.asnumpy(), rtol=1e-3, atol=1e-3)


def test_attention_consistency():
    """Test CanineAttention consistency."""
    pt_config = PTConfig(
        hidden_size=64,
        num_attention_heads=4,
        attention_probs_dropout_prob=0.0,
    )
    ms_config = MSConfig(
        hidden_size=64,
        num_attention_heads=4,
        attention_probs_dropout_prob=0.0,
    )

    torch.manual_seed(42)
    pt_attention = pt_modeling.CanineAttention(pt_config)
    ms_attention = ms_modeling.CanineAttention(ms_config)

    # Copy weights
    pt_state_dict = pt_attention.state_dict()
    ms_params = ms_attention.get_parameters()
    ms_param_dict = {p.name: p for p in ms_params}

    for pt_name, pt_tensor in pt_state_dict.items():
        ms_name = pt_name.replace(".", "_")
        if ms_name in ms_param_dict:
            ms_param_dict[ms_name].set_data(mindspore.Tensor(pt_tensor.numpy()))

    # Create inputs
    batch_size = 2
    seq_length = 16
    pt_hidden = torch.randn(batch_size, seq_length, pt_config.hidden_size)
    ms_hidden = mindspore.Tensor(pt_hidden.numpy())

    # Forward pass
    pt_output = pt_attention(pt_hidden)
    ms_output = ms_attention(ms_hidden)

    # Compare
    assert pt_output[0].shape == ms_output[0].shape
    assert np.allclose(pt_output[0].detach().numpy(), ms_output[0].asnumpy(), rtol=1e-3, atol=1e-3)
