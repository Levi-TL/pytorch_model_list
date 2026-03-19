# AyaVision MindSpore config tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aya_vision import AyaVisionConfig


class TestAyaVisionConfigMS:
    def test_config_import(self):
        """Test that AyaVisionConfig can be imported from mindspore_code"""
        assert AyaVisionConfig is not None

    def test_config_default_creation(self):
        """Test creating config with default values"""
        config = AyaVisionConfig()
        assert config is not None
        assert config.model_type == "aya_vision"
        assert config.image_token_index == 255036
        assert config.downsample_factor == 2
        assert config.vision_feature_select_strategy == "full"
        assert config.vision_feature_layer == -1
        assert config.adapter_layer_norm_eps == 1e-6

    def test_config_custom_values(self):
        """Test creating config with custom values"""
        config = AyaVisionConfig(
            image_token_index=100,
            downsample_factor=4,
            vision_feature_select_strategy="default",
            vision_feature_layer=-2,
            adapter_layer_norm_eps=1e-5,
            tie_word_embeddings=False,
        )
        assert config.image_token_index == 100
        assert config.downsample_factor == 4
        assert config.vision_feature_select_strategy == "default"
        assert config.vision_feature_layer == -2
        assert config.adapter_layer_norm_eps == 1e-5
        assert config.tie_word_embeddings == False

    def test_config_invalid_strategy(self):
        """Test that invalid vision_feature_select_strategy raises ValueError"""
        with pytest.raises(ValueError):
            AyaVisionConfig(vision_feature_select_strategy="invalid")

    def test_config_vision_config(self):
        """Test that vision_config is created properly"""
        config = AyaVisionConfig()
        assert config.vision_config is not None
        assert config.vision_config.hidden_size == 1152

    def test_config_text_config(self):
        """Test that text_config is created properly"""
        config = AyaVisionConfig()
        assert config.text_config is not None
