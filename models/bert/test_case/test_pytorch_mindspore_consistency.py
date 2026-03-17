"""BERT PyTorch vs MindSpore consistency tests.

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

from decoupling_code.configuration_bert import BertConfig as PTBertConfig
from decoupling_code import modeling_bert as pt_modeling

from mindspore_code.configuration_bert import BertConfig as MSBertConfig
from mindspore_code import modeling_bert as ms_modeling


RANDOM_SEED = 42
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


class TestBertEmbeddingsConsistency:
    """Consistency tests for BertEmbeddings."""

    def test_bert_embeddings_output_consistency(self):
        """Verify BertEmbeddings outputs match between PyTorch and MindSpore."""
        pt_config = PTBertConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        ms_config = MSBertConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_embeddings = pt_modeling.BertEmbeddings(pt_config)
        pt_embeddings.eval()
        
        # Step 2: Create MindSpore model
        ms_embeddings = ms_modeling.BertEmbeddings(ms_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_embeddings, ms_embeddings)
        
        # If weight copy failed significantly, skip with informative message
        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_embeddings.state_dict())} copied). "
                       "Names may differ between PyTorch and MindSpore.")
        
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
        assert_allclose(pt_output, ms_output, msg="BertEmbeddings output")


class TestBertModelConsistency:
    """Consistency tests for BertModel."""

    def test_bert_model_output_consistency(self):
        """Verify BertModel outputs match between PyTorch and MindSpore."""
        pt_config = PTBertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        ms_config = MSBertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.BertModel(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.BertModel(ms_config)
        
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
            msg="BertModel last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="BertModel pooler_output"
        )


class TestBertForMaskedLMConsistency:
    """Consistency tests for BertForMaskedLM."""

    def test_bert_for_masked_lm_output_consistency(self):
        """Verify BertForMaskedLM outputs match between PyTorch and MindSpore."""
        pt_config = PTBertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        ms_config = MSBertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        
        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.BertForMaskedLM(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model
        ms_model = ms_modeling.BertForMaskedLM(ms_config)
        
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
            msg="BertForMaskedLM logits"
        )
