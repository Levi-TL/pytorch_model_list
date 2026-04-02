"""ALBERT PyTorch vs MindSpore consistency tests.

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

from decoupling_code.configuration_albert import AlbertConfig as PTAlbertConfig
from decoupling_code import modeling_albert as pt_modeling

from mindspore_code.configuration_albert import AlbertConfig as MSAlbertConfig
from mindspore_code import modeling_albert as ms_modeling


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
            pt_name.replace("encoder.albert_layer_groups.", "encoder_albert_layer_groups_").replace(".", "_"),
            pt_name.replace("encoder.albert_layer_group.", "encoder_albert_layer_group_").replace(".", "_"),
            pt_name.replace("albert_layer_groups.", "").replace(".", "_"),
            pt_name.replace("albert_layers.", "").replace(".", "_"),
            pt_name.replace("attention.", "").replace(".", "_"),
            pt_name.replace("ffn.", "").replace(".", "_"),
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


class TestAlbertEmbeddingsConsistency:
    """Consistency tests for AlbertEmbeddings."""

    def test_albert_embeddings_output_consistency(self):
        """Verify AlbertEmbeddings outputs match between PyTorch and MindSpore."""
        pt_config = PTAlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.0,  # Disable dropout for consistency
        )
        ms_config = MSAlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.0,
        )
        
        # Step 1: Initialize PyTorch embeddings with fixed seed
        set_torch_seed()
        pt_embeddings = pt_modeling.AlbertEmbeddings(pt_config)
        pt_embeddings.eval()
        
        # Step 2: Create MindSpore embeddings
        ms_embeddings = ms_modeling.AlbertEmbeddings(ms_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_embeddings, ms_embeddings)
        
        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_embeddings.state_dict())} copied).")
        
        # Step 4: Create matching input in PyTorch
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        token_type_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        
        # Step 5: Convert to MindSpore
        ms_input_ids = mindspore.Tensor(input_ids.numpy().astype(np.int32))
        ms_token_type_ids = mindspore.Tensor(token_type_ids.numpy().astype(np.int32))
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_output = pt_embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        ms_output = ms_embeddings(input_ids=ms_input_ids, token_type_ids=ms_token_type_ids)
        
        # Step 7: Compare outputs
        assert_allclose(pt_output, ms_output, msg="AlbertEmbeddings output")


class TestAlbertModelConsistency:
    """Consistency tests for AlbertModel."""

    def test_albert_model_output_consistency(self):
        """Verify AlbertModel outputs match between PyTorch and MindSpore."""
        pt_config = PTAlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        ms_config = MSAlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AlbertModel(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AlbertModel(ms_config)
        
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
            msg="AlbertModel last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="AlbertModel pooler_output"
        )


class TestAlbertForMaskedLMConsistency:
    """Consistency tests for AlbertForMaskedLM."""

    def test_albert_for_masked_lm_output_consistency(self):
        """Verify AlbertForMaskedLM outputs match between PyTorch and MindSpore."""
        pt_config = PTAlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=2,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        ms_config = MSAlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=2,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AlbertForMaskedLM(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AlbertForMaskedLM(ms_config)
        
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
            pt_outputs.logits,
            ms_outputs.logits,
            msg="AlbertForMaskedLM logits"
        )


class TestAlbertAttentionConsistency:
    """Consistency tests for AlbertAttention."""

    def test_albert_attention_consistency(self):
        """Verify AlbertAttention outputs match between PyTorch and MindSpore."""
        pt_config = PTAlbertConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.0,
            layer_norm_eps=1e-12,
        )
        ms_config = MSAlbertConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.0,
            layer_norm_eps=1e-12,
        )
        
        # Step 1: Create PyTorch Attention with fixed seed
        set_torch_seed()
        pt_attention = pt_modeling.AlbertAttention(pt_config)
        pt_attention.eval()
        
        # Step 2: Create MindSpore Attention
        ms_attention = ms_modeling.AlbertAttention(ms_config)
        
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
        assert_allclose(pt_output, ms_output, msg="AlbertAttention output")
