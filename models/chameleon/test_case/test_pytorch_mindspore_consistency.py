# Copyright 2025 Chameleon PyTorch vs MindSpore consistency tests
import sys
import os
import math

# Add both paths
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "decoupling_code")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mindspore_code")))

import pytest
import numpy as np

# PyTorch imports
import configuration_chameleon as pt_config
import modeling_chameleon as pt_model
import utils as pt_utils

# MindSpore imports
import configuration_chameleon as ms_config
import modeling_chameleon as ms_model
import utils as ms_utils

try:
    import torch
    PYTORCH_AVAILABLE = True
except ImportError:
    PYTORCH_AVAILABLE = False

try:
    import mindspore
    from mindspore import mint
    MINDSPORE_AVAILABLE = True
except ImportError:
    MINDSPORE_AVAILABLE = False


# Set seeds for reproducibility
def set_seeds(seed=42):
    np.random.seed(seed)
    if PYTORCH_AVAILABLE:
        torch.manual_seed(seed)
    if MINDSPORE_AVAILABLE:
        mindspore.set_seed(seed)


@pytest.mark.consistency
@pytest.mark.skipif(not PYTORCH_AVAILABLE or not MINDSPORE_AVAILABLE, reason="PyTorch or MindSpore not available")
class TestChameleonRMSNormConsistency:
    """Consistency tests for ChameleonRMSNorm"""

    def test_rmsnorm_output_consistency(self):
        """Test RMSNorm output consistency between PyTorch and MindSpore"""
        set_seeds(42)

        batch_size = 2
        seq_len = 10
        hidden_size = 64
        eps = 1e-6

        # Create models
        pt_rmsnorm = pt_model.RMSNorm(hidden_size, eps=eps)
        ms_rmsnorm = ms_model.RMSNorm(hidden_size, eps=eps)

        # Copy weights from PyTorch to MindSpore
        ms_weight = mindspore.Tensor(pt_rmsnorm.weight.detach().cpu().numpy())
        ms_rmsnorm.weight.set_data(ms_weight)

        # Create input
        np_input = np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32)
        pt_input = torch.tensor(np_input)
        ms_input = mindspore.Tensor(np_input)

        # Forward pass
        pt_output = pt_rmsnorm(pt_input)
        ms_output = ms_rmsnorm(ms_input)

        # Compare
        pt_out_np = pt_output.detach().cpu().numpy()
        ms_out_np = ms_output.asnumpy()

        diff = np.abs(pt_out_np - ms_out_np).max()
        print(f"RMSNorm max diff: {diff}")

        # Allow for small numerical differences
        assert diff < 1e-5, f"RMSNorm outputs differ by {diff}"


@pytest.mark.consistency
@pytest.mark.skipif(not PYTORCH_AVAILABLE or not MINDSPORE_AVAILABLE, reason="PyTorch or MindSpore not available")
class TestChameleonMLPConsistency:
    """Consistency tests for ChameleonMLP"""

    def test_mlp_output_consistency(self):
        """Test MLP output consistency between PyTorch and MindSpore"""
        set_seeds(42)

        batch_size = 2
        seq_len = 10
        hidden_size = 64
        intermediate_size = 256

        config_pt = pt_config.ChameleonConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act="silu",
            mlp_bias=False,
        )
        config_ms = ms_config.ChameleonConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act="silu",
            mlp_bias=False,
        )

        pt_mlp = pt_model.ChameleonMLP(config_pt)
        ms_mlp = ms_model.ChameleonMLP(config_ms)

        # Copy weights
        ms_mlp.gate_proj.weight.set_data(mindspore.Tensor(pt_mlp.gate_proj.weight.detach().cpu().numpy()))
        ms_mlp.up_proj.weight.set_data(mindspore.Tensor(pt_mlp.up_proj.weight.detach().cpu().numpy()))
        ms_mlp.down_proj.weight.set_data(mindspore.Tensor(pt_mlp.down_proj.weight.detach().cpu().numpy()))

        # Input
        np_input = np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32)
        pt_input = torch.tensor(np_input)
        ms_input = mindspore.Tensor(np_input)

        # Forward
        pt_output = pt_mlp(pt_input)
        ms_output = ms_mlp(ms_input)

        # Compare
        diff = np.abs(pt_output.detach().cpu().numpy() - ms_output.asnumpy()).max()
        print(f"MLP max diff: {diff}")

        assert diff < 1e-4, f"MLP outputs differ by {diff}"


@pytest.mark.consistency
@pytest.mark.skipif(not PYTORCH_AVAILABLE or not MINDSPORE_AVAILABLE, reason="PyTorch or MindSpore not available")
class TestChameleonAttentionConsistency:
    """Consistency tests for ChameleonAttention"""

    def test_attention_output_consistency(self):
        """Test Attention output consistency between PyTorch and MindSpore"""
        set_seeds(42)

        batch_size = 2
        seq_len = 10
        hidden_size = 64
        num_heads = 8
        num_kv_heads = 8

        config_pt = pt_config.ChameleonConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=128,
        )
        config_ms = ms_config.ChameleonConfig(
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            attention_bias=False,
            attention_dropout=0.0,
            max_position_embeddings=128,
        )

        pt_attn = pt_model.ChameleonAttention(config_pt, layer_idx=0)
        ms_attn = ms_model.ChameleonAttention(config_ms, layer_idx=0)

        # Copy weights
        ms_attn.q_proj.weight.set_data(mindspore.Tensor(pt_attn.q_proj.weight.detach().cpu().numpy().T))
        ms_attn.k_proj.weight.set_data(mindspore.Tensor(pt_attn.k_proj.weight.detach().cpu().numpy().T))
        ms_attn.v_proj.weight.set_data(mindspore.Tensor(pt_attn.v_proj.weight.detach().cpu().numpy().T))
        ms_attn.o_proj.weight.set_data(mindspore.Tensor(pt_attn.o_proj.weight.detach().cpu().numpy().T))

        # Input
        np_input = np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32)
        pt_input = torch.tensor(np_input)
        ms_input = mindspore.Tensor(np_input)

        # Position IDs
        pt_position_ids = torch.arange(seq_len).unsqueeze(0).expand(batch_size, -1)
        ms_position_ids = mint.arange(seq_len).reshape(1, -1).broadcast_to((batch_size, -1))

        # Rotary embeddings
        pt_rotary = pt_model.ChameleonRotaryEmbedding(config_pt)
        ms_rotary = ms_model.ChameleonRotaryEmbedding(config_ms)

        pt_pos_emb = pt_rotary(pt_input, pt_position_ids)
        ms_pos_emb = ms_rotary(ms_input, ms_position_ids)

        # Forward
        pt_output, _ = pt_attn(pt_input, position_ids=pt_position_ids, position_embeddings=pt_pos_emb)
        ms_output, _ = ms_attn(ms_input, position_ids=ms_position_ids, position_embeddings=ms_pos_emb)

        # Compare
        diff = np.abs(pt_output.detach().cpu().numpy() - ms_output.asnumpy()).max()
        print(f"Attention max diff: {diff}")

        # Attention can have larger numerical differences due to matmul
        assert diff < 1e-3, f"Attention outputs differ by {diff}"


@pytest.mark.consistency
@pytest.mark.skipif(not PYTORCH_AVAILABLE or not MINDSPORE_AVAILABLE, reason="PyTorch or MindSpore not available")
class TestChameleonModelConsistency:
    """Consistency tests for ChameleonModel"""

    def test_model_output_consistency(self):
        """Test model output consistency between PyTorch and MindSpore"""
        set_seeds(42)

        batch_size = 2
        seq_len = 5
        vocab_size = 100
        hidden_size = 32
        num_heads = 4
        num_layers = 2

        config_pt = pt_config.ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        config_ms = ms_config.ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=64,
            max_position_embeddings=64,
        )

        pt_model_obj = pt_model.ChameleonModel(config_pt)
        ms_model_obj = ms_model.ChameleonModel(config_ms)

        # Copy embedding weights
        ms_model_obj.embed_tokens.embedding_table.set_data(
            mindspore.Tensor(pt_model_obj.embed_tokens.weight.detach().cpu().numpy())
        )

        # Copy layer weights
        for i in range(num_layers):
            # Self-attention weights
            pt_attn = pt_model_obj.layers[i].self_attn
            ms_attn = ms_model_obj.layers[i].self_attn

            ms_attn.q_proj.weight.set_data(mindspore.Tensor(pt_attn.q_proj.weight.detach().cpu().numpy().T))
            ms_attn.k_proj.weight.set_data(mindspore.Tensor(pt_attn.k_proj.weight.detach().cpu().numpy().T))
            ms_attn.v_proj.weight.set_data(mindspore.Tensor(pt_attn.v_proj.weight.detach().cpu().numpy().T))
            ms_attn.o_proj.weight.set_data(mindspore.Tensor(pt_attn.o_proj.weight.detach().cpu().numpy().T))

            # MLP weights
            pt_mlp = pt_model_obj.layers[i].mlp
            ms_mlp = ms_model_obj.layers[i].mlp

            ms_mlp.gate_proj.weight.set_data(mindspore.Tensor(pt_mlp.gate_proj.weight.detach().cpu().numpy().T))
            ms_mlp.up_proj.weight.set_data(mindspore.Tensor(pt_mlp.up_proj.weight.detach().cpu().numpy().T))
            ms_mlp.down_proj.weight.set_data(mindspore.Tensor(pt_mlp.down_proj.weight.detach().cpu().numpy().T))

            # Norm weights
            ms_model_obj.layers[i].input_layernorm.weight.set_data(
                mindspore.Tensor(pt_model_obj.layers[i].input_layernorm.weight.detach().cpu().numpy())
            )
            ms_model_obj.layers[i].post_attention_layernorm.weight.set_data(
                mindspore.Tensor(pt_model_obj.layers[i].post_attention_layernorm.weight.detach().cpu().numpy())
            )

        # Final norm
        ms_model_obj.norm.weight.set_data(
            mindspore.Tensor(pt_model_obj.norm.weight.detach().cpu().numpy())
        )

        # Input
        np_input = np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32)
        pt_input = torch.tensor(np_input, dtype=torch.long)
        ms_input = mindspore.Tensor(np_input, mindspore.int32)

        # Forward
        pt_output = pt_model_obj(pt_input)
        ms_output = ms_model_obj(ms_input)

        # Compare
        diff = np.abs(pt_output.last_hidden_state.detach().cpu().numpy() - ms_output.last_hidden_state.asnumpy()).max()
        print(f"Model max diff: {diff}")

        # Full model can have larger differences due to accumulated errors
        assert diff < 0.5, f"Model outputs differ by {diff}"


@pytest.mark.consistency
@pytest.mark.skipif(not PYTORCH_AVAILABLE or not MINDSPORE_AVAILABLE, reason="PyTorch or MindSpore not available")
class TestChameleonCausalLMConsistency:
    """Consistency tests for ChameleonForConditionalGeneration"""

    def test_causal_lm_output_consistency(self):
        """Test causal LM output consistency between PyTorch and MindSpore"""
        set_seeds(42)

        batch_size = 2
        seq_len = 5
        vocab_size = 100
        hidden_size = 32
        num_heads = 4
        num_layers = 2

        config_pt = pt_config.ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        config_ms = ms_config.ChameleonConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_attention_heads=num_heads,
            num_key_value_heads=num_heads,
            num_hidden_layers=num_layers,
            intermediate_size=64,
            max_position_embeddings=64,
        )

        pt_lm = pt_model.ChameleonForConditionalGeneration(config_pt)
        ms_lm = ms_model.ChameleonForConditionalGeneration(config_ms)

        # Copy model weights
        pt_base = pt_lm.model
        ms_base = ms_lm.model

        # Embedding
        ms_base.embed_tokens.embedding_table.set_data(
            mindspore.Tensor(pt_base.embed_tokens.weight.detach().cpu().numpy())
        )

        # Layers
        for i in range(num_layers):
            pt_attn = pt_base.layers[i].self_attn
            ms_attn = ms_base.layers[i].self_attn

            ms_attn.q_proj.weight.set_data(mindspore.Tensor(pt_attn.q_proj.weight.detach().cpu().numpy().T))
            ms_attn.k_proj.weight.set_data(mindspore.Tensor(pt_attn.k_proj.weight.detach().cpu().numpy().T))
            ms_attn.v_proj.weight.set_data(mindspore.Tensor(pt_attn.v_proj.weight.detach().cpu().numpy().T))
            ms_attn.o_proj.weight.set_data(mindspore.Tensor(pt_attn.o_proj.weight.detach().cpu().numpy().T))

            pt_mlp = pt_base.layers[i].mlp
            ms_mlp = ms_base.layers[i].mlp

            ms_mlp.gate_proj.weight.set_data(mindspore.Tensor(pt_mlp.gate_proj.weight.detach().cpu().numpy().T))
            ms_mlp.up_proj.weight.set_data(mindspore.Tensor(pt_mlp.up_proj.weight.detach().cpu().numpy().T))
            ms_mlp.down_proj.weight.set_data(mindspore.Tensor(pt_mlp.down_proj.weight.detach().cpu().numpy().T))

            ms_base.layers[i].input_layernorm.weight.set_data(
                mindspore.Tensor(pt_base.layers[i].input_layernorm.weight.detach().cpu().numpy())
            )
            ms_base.layers[i].post_attention_layernorm.weight.set_data(
                mindspore.Tensor(pt_base.layers[i].post_attention_layernorm.weight.detach().cpu().numpy())
            )

        ms_base.norm.weight.set_data(mindspore.Tensor(pt_base.norm.weight.detach().cpu().numpy()))

        # LM head
        ms_lm.lm_head.weight.set_data(mindspore.Tensor(pt_lm.lm_head.weight.detach().cpu().numpy().T))

        # Input
        np_input = np.random.randint(0, vocab_size, (batch_size, seq_len)).astype(np.int32)
        pt_input = torch.tensor(np_input, dtype=torch.long)
        ms_input = mindspore.Tensor(np_input, mindspore.int32)

        # Forward
        pt_output = pt_lm(pt_input)
        ms_output = ms_lm(ms_input)

        # Compare logits
        diff = np.abs(pt_output.logits.detach().cpu().numpy() - ms_output.logits.asnumpy()).max()
        print(f"CausalLM logits max diff: {diff}")

        assert diff < 0.5, f"CausalLM logits differ by {diff}"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "consistency"])
