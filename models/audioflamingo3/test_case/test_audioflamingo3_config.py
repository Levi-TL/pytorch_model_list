# AudioFlamingo3 Config Tests (PyTorch)

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_audioflamingo3 import (
    AudioFlamingo3Config,
    AudioFlamingo3EncoderConfig,
)


class TestAudioFlamingo3EncoderConfig:
    """Test AudioFlamingo3EncoderConfig"""

    def test_encoder_config_creation(self):
        """Test creating encoder config with defaults"""
        config = AudioFlamingo3EncoderConfig()
        assert config.hidden_size == 1280
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 20
        assert config.intermediate_size == 5120
        assert config.num_mel_bins == 128
        assert config.dropout == 0.0

    def test_encoder_config_custom_values(self):
        """Test creating encoder config with custom values"""
        config = AudioFlamingo3EncoderConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=8,
            intermediate_size=512,
            num_mel_bins=80,
            dropout=0.1,
        )
        assert config.hidden_size == 256
        assert config.num_hidden_layers == 2
        assert config.num_attention_heads == 8
        assert config.intermediate_size == 512
        assert config.num_mel_bins == 80
        assert config.dropout == 0.1

    def test_encoder_config_attribute_map(self):
        """Test attribute mapping works correctly"""
        config = AudioFlamingo3EncoderConfig()
        # Check attribute mapping
        assert config.d_model == config.hidden_size
        assert config.encoder_layers == config.num_hidden_layers
        assert config.encoder_attention_heads == config.num_attention_heads
        assert config.encoder_ffn_dim == config.intermediate_size


class TestAudioFlamingo3Config:
    """Test AudioFlamingo3Config"""

    def test_config_creation(self):
        """Test creating main config with defaults"""
        config = AudioFlamingo3Config()
        assert config.audio_token_id == 151669
        assert config.projector_hidden_act == "gelu"
        assert config.projector_bias is True
        assert hasattr(config, 'audio_config')
        assert hasattr(config, 'text_config')

    def test_config_with_custom_audio_config(self):
        """Test creating config with custom audio config"""
        audio_config = AudioFlamingo3EncoderConfig(
            hidden_size=256,
            num_hidden_layers=2,
        )
        config = AudioFlamingo3Config(
            audio_config=audio_config,
            audio_token_id=1000,
        )
        assert config.audio_config.hidden_size == 256
        assert config.audio_config.num_hidden_layers == 2
        assert config.audio_token_id == 1000

    def test_config_with_dict_audio_config(self):
        """Test creating config with dict audio config"""
        config = AudioFlamingo3Config(
            audio_config={"hidden_size": 512, "num_hidden_layers": 4},
        )
        assert config.audio_config.hidden_size == 512
        assert config.audio_config.num_hidden_layers == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
