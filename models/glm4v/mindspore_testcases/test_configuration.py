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

"""Tests for configuration_glm4v.py (MindSpore version)."""

import pytest
import sys
import os
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mindspore_code.configuration_glm4v import (
        Glm4vVisionConfig,
        Glm4vTextConfig,
        Glm4vConfig,
    )
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE = False


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vVisionConfig:
    """Test cases for Glm4vVisionConfig (MindSpore)."""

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

    def test_save_and_load_pretrained(self):
        """Test saving and loading configuration."""
        config = Glm4vVisionConfig(depth=10, hidden_size=512)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            
            loaded_config = Glm4vVisionConfig.from_pretrained(tmpdir)
            
            assert loaded_config.depth == 10
            assert loaded_config.hidden_size == 512

    def test_patch_size_division(self):
        """Test that patch_size divides image_size correctly."""
        config = Glm4vVisionConfig(image_size=336, patch_size=14)
        assert config.image_size % config.patch_size == 0


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vTextConfig:
    """Test cases for Glm4vTextConfig (MindSpore)."""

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
        assert config.initializer_range == 0.02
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
            num_key_value_heads=4,
            hidden_act="gelu",
            max_position_embeddings=16384,
            use_cache=False,
        )
        
        assert config.vocab_size == 100000
        assert config.hidden_size == 2048
        assert config.intermediate_size == 8192
        assert config.num_hidden_layers == 20
        assert config.num_attention_heads == 16
        assert config.num_key_value_heads == 4
        assert config.hidden_act == "gelu"
        assert config.max_position_embeddings == 16384
        assert config.use_cache is False

    def test_model_type(self):
        """Test model_type attribute."""
        config = Glm4vTextConfig()
        assert config.model_type == "glm4v_text"

    def test_base_config_key(self):
        """Test base_config_key attribute."""
        config = Glm4vTextConfig()
        assert config.base_config_key == "text_config"

    def test_keys_to_ignore_at_inference(self):
        """Test keys_to_ignore_at_inference attribute."""
        config = Glm4vTextConfig()
        assert "past_key_values" in config.keys_to_ignore_at_inference


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vConfig:
    """Test cases for Glm4vConfig (MindSpore)."""

    def test_default_initialization(self):
        """Test default initialization of Glm4vConfig."""
        config = Glm4vConfig()
        
        assert isinstance(config.vision_config, Glm4vVisionConfig)
        assert isinstance(config.text_config, Glm4vTextConfig)
        assert config.vision_config.depth == 24
        assert config.text_config.hidden_size == 4096
        assert config.image_token_id == 151343
        assert config.video_token_id == 151344
        assert config.image_start_token_id == 151339
        assert config.image_end_token_id == 151340
        assert config.video_start_token_id == 151341
        assert config.video_end_token_id == 151342

    def test_custom_subconfigs(self):
        """Test initialization with custom sub-configs."""
        vision_config = Glm4vVisionConfig(depth=12)
        text_config = Glm4vTextConfig(hidden_size=2048)
        
        config = Glm4vConfig(
            vision_config=vision_config,
            text_config=text_config,
            image_token_id=999999,
        )
        
        assert config.vision_config.depth == 12
        assert config.text_config.hidden_size == 2048
        assert config.image_token_id == 999999

    def test_subconfig_dict_initialization(self):
        """Test initialization with dictionary sub-configs."""
        config = Glm4vConfig(
            vision_config={"depth": 8, "hidden_size": 512},
            text_config={"hidden_size": 1024},
        )
        
        assert config.vision_config.depth == 8
        assert config.vision_config.hidden_size == 512
        assert config.text_config.hidden_size == 1024

    def test_model_type(self):
        """Test model_type attribute."""
        config = Glm4vConfig()
        assert config.model_type == "glm4v"

    def test_sub_configs_attribute(self):
        """Test sub_configs attribute."""
        config = Glm4vConfig()
        assert "vision_config" in config.sub_configs
        assert "text_config" in config.sub_configs
