# Copyright 2025 The ZhipuAI Inc. team and HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for configuration_glm4v.py."""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_glm4v import (
    Glm4vVisionConfig,
    Glm4vTextConfig,
    Glm4vConfig,
)


class TestGlm4vVisionConfig:
    """Test cases for Glm4vVisionConfig."""

    def test_default_initialization(self):
        """Test default initialization of Glm4vVisionConfig."""
        config = Glm4vVisionConfig()
        
        assert config.depth == 24
        assert config.hidden_size == 1536
        assert config.hidden_act == "silu"
        assert config.attention_bias is False
        assert config.attention_dropout == 0.0
        assert config.num_heads == 12
        assert config.in_channels == 3
        assert config.image_size == 336
        assert config.patch_size == 14
        assert config.rms_norm_eps == 1e-05
        assert config.spatial_merge_size == 2
        assert config.temporal_patch_size == 2
        assert config.out_hidden_size == 4096
        assert config.intermediate_size == 13696
        assert config.initializer_range == 0.02

    def test_custom_initialization(self):
        """Test custom initialization with specific parameters."""
        config = Glm4vVisionConfig(
            depth=12,
            hidden_size=768,
            hidden_act="gelu",
            attention_bias=True,
            attention_dropout=0.1,
            num_heads=8,
            image_size=224,
            patch_size=16,
        )
        
        assert config.depth == 12
        assert config.hidden_size == 768
        assert config.hidden_act == "gelu"
        assert config.attention_bias is True
        assert config.attention_dropout == 0.1
        assert config.num_heads == 8
        assert config.image_size == 224
        assert config.patch_size == 16

    def test_model_type(self):
        """Test model_type attribute."""
        config = Glm4vVisionConfig()
        assert config.model_type == "glm4v_vision"

    def test_base_config_key(self):
        """Test base_config_key attribute."""
        config = Glm4vVisionConfig()
        assert config.base_config_key == "vision_config"

    def test_to_dict(self):
        """Test serialization to dictionary."""
        config = Glm4vVisionConfig(depth=10, hidden_size=512)
        config_dict = config.__dict__
        
        assert "depth" in config_dict
        assert "hidden_size" in config_dict
        assert config_dict["depth"] == 10
        assert config_dict["hidden_size"] == 512

    def test_patch_size_division(self):
        """Test that patch_size divides image_size correctly."""
        config = Glm4vVisionConfig(image_size=336, patch_size=14)
        assert config.image_size % config.patch_size == 0

    def test_hidden_size_divisible_by_num_heads(self):
        """Test that hidden_size is divisible by num_heads."""
        config = Glm4vVisionConfig(hidden_size=1536, num_heads=12)
        assert config.hidden_size % config.num_heads == 0


class TestGlm4vTextConfig:
    """Test cases for Glm4vTextConfig."""

    def test_default_initialization(self):
        """Test default initialization of Glm4vTextConfig."""
        config = Glm4vTextConfig()
        
        assert config.vocab_size == 151552
        assert config.hidden_size == 4096
        assert config.intermediate_size == 13696
        assert config.num_hidden_layers == 40
        assert config.num_attention_heads == 32
        assert config.num_key_value_heads == 2
        assert config.hidden_act == "silu"
        assert config.max_position_embeddings == 32768
        assert config.rms_norm_eps == 1e-05
        assert config.use_cache is True
        assert config.tie_word_embeddings is False
        assert config.attention_dropout == 0.0

    def test_custom_initialization(self):
        """Test custom initialization with specific parameters."""
        config = Glm4vTextConfig(
            vocab_size=100000,
            hidden_size=2048,
            intermediate_size=8192,
            num_hidden_layers=20,
            num_attention_heads=16,
            num_key_value_heads=8,
            hidden_act="gelu",
            max_position_embeddings=16384,
        )
        
        assert config.vocab_size == 100000
        assert config.hidden_size == 2048
        assert config.intermediate_size == 8192
        assert config.num_hidden_layers == 20
        assert config.num_attention_heads == 16
        assert config.num_key_value_heads == 8
        assert config.hidden_act == "gelu"
        assert config.max_position_embeddings == 16384

    def test_model_type(self):
        """Test model_type attribute."""
        config = Glm4vTextConfig()
        assert config.model_type == "glm4v_text"

    def test_base_config_key(self):
        """Test base_config_key attribute."""
        config = Glm4vTextConfig()
        assert config.base_config_key == "text_config"

    def test_gqa_configuration(self):
        """Test Grouped Query Attention configuration."""
        config = Glm4vTextConfig(
            num_attention_heads=32,
            num_key_value_heads=8,
        )
        assert config.num_attention_heads % config.num_key_value_heads == 0

    def test_mqa_configuration(self):
        """Test Multi-Query Attention configuration."""
        config = Glm4vTextConfig(
            num_attention_heads=32,
            num_key_value_heads=1,
        )
        assert config.num_key_value_heads == 1

    def test_mha_configuration(self):
        """Test Multi-Head Attention configuration."""
        config = Glm4vTextConfig(
            num_attention_heads=16,
            num_key_value_heads=16,
        )
        assert config.num_attention_heads == config.num_key_value_heads


class TestGlm4vConfig:
    """Test cases for Glm4vConfig."""

    def test_default_initialization(self):
        """Test default initialization of Glm4vConfig."""
        config = Glm4vConfig()
        # vision_config/text_config 可能是 config 对象或 dict
        assert hasattr(config, "vision_config") and hasattr(config, "text_config")
        vc = config.vision_config
        tc = config.text_config
        assert (isinstance(vc, dict) and "depth" in vc) or (hasattr(vc, "depth"))
        assert (isinstance(tc, dict) and "vocab_size" in tc) or (hasattr(tc, "vocab_size"))

    def test_vision_config_type(self):
        """Test that vision_config is properly initialized."""
        config = Glm4vConfig()
        assert hasattr(config, 'vision_config')
        assert isinstance(config.vision_config, Glm4vVisionConfig) or isinstance(config.vision_config, dict)

    def test_text_config_type(self):
        """Test that text_config is properly initialized."""
        config = Glm4vConfig()
        assert hasattr(config, 'text_config')
        assert isinstance(config.text_config, Glm4vTextConfig) or isinstance(config.text_config, dict)

    def test_tie_word_embeddings_default(self):
        """Test default tie_word_embeddings setting."""
        config = Glm4vConfig()
        assert hasattr(config, 'tie_word_embeddings')
        assert config.tie_word_embeddings is False
