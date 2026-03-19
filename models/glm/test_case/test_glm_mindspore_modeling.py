# Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.

import sys
import os
import pytest
import numpy as np

import mindspore

# Add mindspore_code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

from configuration_glm import GlmConfig
from modeling_glm import GlmModel, GlmForCausalLM, GlmRMSNorm, GlmMLP, GlmAttention


@pytest.mark.mindspore
class TestGlmRMSNormMindSpore:
    """Tests for GlmRMSNorm with MindSpore."""
    
    def test_rms_norm_shape(self):
        """Test RMS norm maintains shape."""
        config = GlmConfig(hidden_size=512)
        rms_norm = GlmRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        input_tensor = mindspore.Tensor(np.random.randn(2, 10, config.hidden_size), mindspore.float32)
        output = rms_norm(input_tensor)
        
        assert output.shape == input_tensor.shape
    
    def test_rms_norm_dtype(self):
        """Test RMS norm preserves dtype."""
        config = GlmConfig(hidden_size=512)
        rms_norm = GlmRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        input_tensor = mindspore.Tensor(np.random.randn(2, 10, config.hidden_size).astype(np.float32), mindspore.float32)
        output = rms_norm(input_tensor)
        
        assert output.dtype == mindspore.float32


@pytest.mark.mindspore
class TestGlmMLPMindSpore:
    """Tests for GlmMLP with MindSpore."""
    
    def test_mlp_forward(self):
        """Test MLP forward pass."""
        config = GlmConfig(hidden_size=512, intermediate_size=1024)
        mlp = GlmMLP(config)
        
        input_tensor = mindspore.Tensor(np.random.randn(2, 10, config.hidden_size).astype(np.float32), mindspore.float32)
        output = mlp(input_tensor)
        
        assert output.shape == input_tensor.shape
    
    def test_mlp_activation(self):
        """Test MLP activation function."""
        config = GlmConfig(hidden_size=512, intermediate_size=1024, hidden_act="silu")
        mlp = GlmMLP(config)
        
        # Just verify it runs without error
        input_tensor = mindspore.Tensor(np.random.randn(2, 10, config.hidden_size).astype(np.float32), mindspore.float32)
        output = mlp(input_tensor)
        
        assert output is not None
        assert not np.isnan(output.asnumpy()).any()


@pytest.mark.mindspore
class TestGlmAttentionMindSpore:
    """Tests for GlmAttention with MindSpore."""
    
    def test_attention_forward(self):
        """Test attention forward pass."""
        config = GlmConfig(
            hidden_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
        )
        attention = GlmAttention(config, layer_idx=0)
        
        batch_size = 2
        seq_len = 10
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, config.hidden_size).astype(np.float32), mindspore.float32)
        
        # Create position embeddings
        position_ids = mindspore.Tensor(np.arange(seq_len), mindspore.int32).reshape(1, seq_len).broadcast_to((batch_size, seq_len))
        cos = mindspore.Tensor(np.random.randn(batch_size, seq_len, config.head_dim).astype(np.float32), mindspore.float32)
        sin = mindspore.Tensor(np.random.randn(batch_size, seq_len, config.head_dim).astype(np.float32), mindspore.float32)
        position_embeddings = (cos, sin)
        
        output, attn_weights = attention(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
        )
        
        assert output.shape == hidden_states.shape
    
    def test_attention_gqa(self):
        """Test Grouped Query Attention."""
        config = GlmConfig(
            hidden_size=512,
            num_attention_heads=8,
            num_key_value_heads=2,  # GQA: 8 query heads share 2 key/value heads
            head_dim=64,
        )
        attention = GlmAttention(config, layer_idx=0)
        
        assert attention.num_key_value_groups == 4  # 8 / 2 = 4


@pytest.mark.mindspore
class TestGlmModelMindSpore:
    """Tests for GlmModel with MindSpore."""
    
    def test_model_forward(self):
        """Test model forward pass."""
        config = GlmConfig(
            vocab_size=1000,
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=1024,
            pad_token_id=0,
        )
        model = GlmModel(config)
        
        batch_size = 2
        seq_len = 10
        input_ids = mindspore.Tensor(np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32), mindspore.int32)
        
        outputs = model(input_ids=input_ids)
        
        assert outputs.last_hidden_state is not None
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    
    def test_model_with_inputs_embeds(self):
        """Test model with inputs_embeds."""
        config = GlmConfig(
            vocab_size=1000,
            hidden_size=512,
            num_hidden_layers=2,
            num_attention_heads=8,
            intermediate_size=1024,
            pad_token_id=0,
        )
        model = GlmModel(config)
        
        batch_size = 2
        seq_len = 10
        inputs_embeds = mindspore.Tensor(np.random.randn(batch_size, seq_len, config.hidden_size).astype(np.float32), mindspore.float32)
        
        outputs = model(inputs_embeds=inputs_embeds)
        
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    
    def test_model_invalid_input(self):
        """Test model with invalid input combination."""
        config = GlmConfig(hidden_size=512, num_hidden_layers=2, pad_token_id=0, vocab_size=1000)
        model = GlmModel(config)
        
        with pytest.raises(ValueError):
            # Both input_ids and inputs_embeds provided - should raise
            model(input_ids=mindspore.Tensor(np.random.randint(0, 100, (2, 10)).astype(np.int32), mindspore.int32), 
                  inputs_embeds=mindspore.Tensor(np.random.randn(2, 10, 512).astype(np.float32), mindspore.float32))
        
        with pytest.raises(ValueError):
            # Neither input_ids nor inputs_embeds provided - should raise
            model()
    
    def test_model_gradient_checkpointing(self):
        """Test model has gradient checkpointing attribute."""
        config = GlmConfig(hidden_size=512, num_hidden_layers=2, pad_token_id=0, vocab_size=1000)
        model = GlmModel(config)
        
        assert hasattr(model, 'gradient_checkpointing')


@pytest.mark.mindspore
class TestGlmForCausalLMMindSpore:
    """Tests for GlmForCausalLM with MindSpore."""
    
    def test_causal_lm_forward(self):
        """Test Causal LM forward pass."""
        config = GlmConfig(
            vocab_size=1000,
            hidden_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            num_key_value_heads=2,
            head_dim=64,
            intermediate_size=1024,
            pad_token_id=0,
        )
        model = GlmForCausalLM(config)
        
        batch_size = 2
        seq_len = 10
        input_ids = mindspore.Tensor(np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32), mindspore.int32)
        
        outputs = model(input_ids=input_ids)
        
        assert outputs.logits is not None
        assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
    
    def test_causal_lm_with_labels(self):
        """Test Causal LM with labels for loss computation."""
        config = GlmConfig(
            vocab_size=1000,
            hidden_size=512,
            num_hidden_layers=2,
            num_attention_heads=8,
            intermediate_size=1024,
            pad_token_id=0,
        )
        model = GlmForCausalLM(config)
        
        batch_size = 2
        seq_len = 10
        input_ids = mindspore.Tensor(np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32), mindspore.int32)
        labels = mindspore.Tensor(np.random.randint(0, config.vocab_size, (batch_size, seq_len)).astype(np.int32), mindspore.int32)
        
        outputs = model(input_ids=input_ids, labels=labels)
        
        assert outputs.loss is not None
    
    def test_causal_lm_generation_mixin(self):
        """Test Causal LM has GenerationMixin."""
        config = GlmConfig(hidden_size=512, num_hidden_layers=2, pad_token_id=0, vocab_size=1000)
        model = GlmForCausalLM(config)
        
        # Check that model has required attributes
        assert hasattr(model, 'model')
        assert hasattr(model, 'lm_head')
        assert model.vocab_size == config.vocab_size
