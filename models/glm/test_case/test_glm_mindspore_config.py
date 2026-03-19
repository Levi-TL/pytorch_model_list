# Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.

import sys
import os
import pytest

# Add mindspore_code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

from configuration_glm import GlmConfig


@pytest.mark.mindspore
class TestGlmConfigMindSpore:
    """Tests for GlmConfig class with MindSpore backend."""
    
    def test_config_default_initialization(self):
        """Test default config initialization."""
        config = GlmConfig()
        
        assert config.vocab_size == 151552
        assert config.hidden_size == 4096
        assert config.intermediate_size == 13696
        assert config.num_hidden_layers == 40
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 2
        assert config.head_dim == 128
        assert config.hidden_act == "silu"
        assert config.max_position_embeddings == 131072
        assert config.rms_norm_eps == 0.00000015625
        assert config.use_cache is True
        assert config.attention_bias is True
    
    def test_config_custom_initialization(self):
        """Test custom config initialization."""
        config = GlmConfig(
            vocab_size=1000,
            hidden_size=512,
            intermediate_size=1024,
            num_hidden_layers=6,
            num_attention_heads=8,
            num_key_value_heads=4,
            head_dim=64,
        )
        
        assert config.vocab_size == 1000
        assert config.hidden_size == 512
        assert config.intermediate_size == 1024
        assert config.num_hidden_layers == 6
        assert config.num_attention_heads == 8
        assert config.num_key_value_heads == 4
        assert config.head_dim == 64
    
    def test_config_model_type(self):
        """Test model type attribute."""
        config = GlmConfig()
        assert config.model_type == "glm"
    
    def test_config_to_dict(self):
        """Test converting config to dictionary."""
        config = GlmConfig(vocab_size=1000, hidden_size=512)
        config_dict = config.to_dict()
        
        assert config_dict["vocab_size"] == 1000
        assert config_dict["hidden_size"] == 512
        assert "kwargs" not in config_dict
    
    def test_config_save_and_load(self, tmp_path):
        """Test saving and loading config."""
        config = GlmConfig(
            vocab_size=1000,
            hidden_size=512,
            num_hidden_layers=6,
        )
        
        save_dir = tmp_path / "test_config"
        config.save_pretrained(save_dir)
        
        loaded_config = GlmConfig.from_pretrained(save_dir)
        
        assert loaded_config.vocab_size == 1000
        assert loaded_config.hidden_size == 512
        assert loaded_config.num_hidden_layers == 6
    
    def test_config_rope_parameters(self):
        """Test RoPE parameters."""
        config = GlmConfig()
        
        assert "rope_theta" in config.rope_parameters
        assert config.rope_parameters["rope_theta"] == 10000.0
    
    def test_config_token_ids(self):
        """Test token ID configuration."""
        config = GlmConfig()
        
        assert config.pad_token_id == 151329
        assert config.bos_token_id is None
        assert isinstance(config.eos_token_id, list)
        assert 151329 in config.eos_token_id
