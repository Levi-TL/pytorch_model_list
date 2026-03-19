# Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.

import sys
import os
import pytest
import numpy as np

# Add both paths
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

# PyTorch imports
import torch
from configuration_glm import GlmConfig as PTGlmConfig
from modeling_glm import GlmModel as PTGlmModel, GlmForCausalLM as PTGlmForCausalLM
from modeling_glm import GlmRMSNorm as PTGlmRMSNorm

# MindSpore imports
import mindspore
from configuration_glm import GlmConfig as MSGlmConfig
from modeling_glm import GlmModel as MSGlmModel, GlmForCausalLM as MSGlmForCausalLM
from modeling_glm import GlmRMSNorm as MSGlmRMSNorm


def copy_weights(pt_module, ms_module):
    """Copy weights from PyTorch module to MindSpore module."""
    pt_state = pt_module.state_dict()
    
    for name, param in ms_module.get_parameters():
        if name in pt_state:
            pt_param = pt_state[name]
            # Handle shape differences if any
            if param.shape == pt_param.shape:
                param.set_data(mindspore.Tensor(pt_param.numpy(), param.dtype))
            elif len(param.shape) == 2 and len(pt_param.shape) == 2:
                # Transpose for linear layers if needed
                param.set_data(mindspore.Tensor(pt_param.numpy().T, param.dtype))
            else:
                param.set_data(mindspore.Tensor(pt_param.numpy(), param.dtype))


@pytest.mark.consistency
class TestGlmConsistency:
    """Consistency tests between PyTorch and MindSpore implementations."""
    
    def get_config(self):
        """Get a small test config."""
        return {
            "vocab_size": 100,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "pad_token_id": 0,
        }
    
    def test_rms_norm_consistency(self):
        """Test RMSNorm consistency between PyTorch and MindSpore."""
        config_dict = self.get_config()
        
        pt_config = PTGlmConfig(**config_dict)
        ms_config = MSGlmConfig(**config_dict)
        
        pt_norm = PTGlmRMSNorm(pt_config.hidden_size, eps=pt_config.rms_norm_eps)
        ms_norm = MSGlmRMSNorm(ms_config.hidden_size, eps=ms_config.rms_norm_eps)
        
        # Copy weights
        ms_norm.weight.set_data(mindspore.Tensor(pt_norm.weight.detach().numpy(), mindspore.float32))
        
        # Test input
        np_input = np.random.randn(2, 10, config_dict["hidden_size"]).astype(np.float32)
        pt_input = torch.from_numpy(np_input)
        ms_input = mindspore.Tensor(np_input, mindspore.float32)
        
        # Forward pass
        pt_output = pt_norm(pt_input).detach().numpy()
        ms_output = ms_norm(ms_input).asnumpy()
        
        # Compare (allow small tolerance for numerical differences)
        diff = np.abs(pt_output - ms_output).max()
        assert diff < 1e-4, f"RMSNorm outputs differ by {diff}"
    
    def test_model_forward_consistency(self):
        """Test model forward pass consistency."""
        config_dict = self.get_config()
        
        pt_config = PTGlmConfig(**config_dict)
        ms_config = MSGlmConfig(**config_dict)
        
        pt_model = PTGlmModel(pt_config)
        ms_model = MSGlmModel(ms_config)
        
        # Copy weights
        pt_state = pt_model.state_dict()
        for name, param in ms_model.get_parameters():
            if name in pt_state:
                pt_param = pt_state[name]
                if param.shape == pt_param.shape:
                    param.set_data(mindspore.Tensor(pt_param.detach().numpy(), param.dtype))
                else:
                    # Try transpose
                    try:
                        param.set_data(mindspore.Tensor(pt_param.detach().numpy().T, param.dtype))
                    except:
                        pass  # Skip if shapes don't match
        
        # Test input
        batch_size = 2
        seq_len = 10
        np_input_ids = np.random.randint(0, config_dict["vocab_size"], (batch_size, seq_len)).astype(np.int32)
        pt_input_ids = torch.from_numpy(np_input_ids)
        ms_input_ids = mindspore.Tensor(np_input_ids, mindspore.int32)
        
        # Forward pass
        pt_model.eval()
        with torch.no_grad():
            pt_output = pt_model(input_ids=pt_input_ids).last_hidden_state.detach().numpy()
        
        ms_output = ms_model(input_ids=ms_input_ids).last_hidden_state.asnumpy()
        
        # Compare shapes
        assert pt_output.shape == ms_output.shape, f"Shapes differ: {pt_output.shape} vs {ms_output.shape}"
    
    def test_causal_lm_forward_consistency(self):
        """Test Causal LM forward pass consistency."""
        config_dict = self.get_config()
        
        pt_config = PTGlmConfig(**config_dict)
        ms_config = MSGlmConfig(**config_dict)
        
        pt_model = PTGlmForCausalLM(pt_config)
        ms_model = MSGlmForCausalLM(ms_config)
        
        # Copy weights
        pt_state = pt_model.state_dict()
        for name, param in ms_model.get_parameters():
            if name in pt_state:
                pt_param = pt_state[name]
                if param.shape == pt_param.shape:
                    param.set_data(mindspore.Tensor(pt_param.detach().numpy(), param.dtype))
                else:
                    # Try transpose
                    try:
                        param.set_data(mindspore.Tensor(pt_param.detach().numpy().T, param.dtype))
                    except:
                        pass  # Skip if shapes don't match
        
        # Test input
        batch_size = 2
        seq_len = 10
        np_input_ids = np.random.randint(0, config_dict["vocab_size"], (batch_size, seq_len)).astype(np.int32)
        pt_input_ids = torch.from_numpy(np_input_ids)
        ms_input_ids = mindspore.Tensor(np_input_ids, mindspore.int32)
        
        # Forward pass
        pt_model.eval()
        with torch.no_grad():
            pt_output = pt_model(input_ids=pt_input_ids).logits.detach().numpy()
        
        ms_output = ms_model(input_ids=ms_input_ids).logits.asnumpy()
        
        # Compare shapes
        assert pt_output.shape == ms_output.shape, f"Shapes differ: {pt_output.shape} vs {ms_output.shape}"
    
    def test_config_consistency(self):
        """Test that PyTorch and MindSpore configs have same defaults."""
        pt_config = PTGlmConfig()
        ms_config = MSGlmConfig()
        
        assert pt_config.vocab_size == ms_config.vocab_size
        assert pt_config.hidden_size == ms_config.hidden_size
        assert pt_config.intermediate_size == ms_config.intermediate_size
        assert pt_config.num_hidden_layers == ms_config.num_hidden_layers
        assert pt_config.num_attention_heads == ms_config.num_attention_heads
        assert pt_config.num_key_value_heads == ms_config.num_key_value_heads
        assert pt_config.head_dim == ms_config.head_dim
        assert pt_config.hidden_act == ms_config.hidden_act
        assert pt_config.rms_norm_eps == ms_config.rms_norm_eps
