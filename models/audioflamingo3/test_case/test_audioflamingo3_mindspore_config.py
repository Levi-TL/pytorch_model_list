# AudioFlamingo3 Config tests (MindSpore)

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_audioflamingo3 import (
    AudioFlamingo3Config,
    AudioFlamingo3EncoderConfig,
)


class TestAudioFlamingo3EncoderConfigMS:
    def test_import_config(self):
        """Test that AudioFlamingo3EncoderConfig can be imported"""
        assert AudioFlamingo3EncoderConfig is not None

    def test_default_config_creation(self):
        """Test creating config with default values"""
        config = AudioFlamingo3EncoderConfig()
        assert config.num_mel_bins == 128
        assert config.num_hidden_layers == 32
        assert config.num_attention_heads == 20
        assert config.hidden_size == 1280
        assert config.intermediate_size == 5120
        assert config.dropout == 0.0
        assert config.activation_function == "gelu"

    def test_custom_config_creation(self):
        """Test creating config with custom values"""
        config = AudioFlamingo3EncoderConfig(
            num_mel_bins=80,
            num_hidden_layers=12,
            num_attention_heads=8,
            hidden_size=512,
            intermediate_size=2048,
        )
        assert config.num_mel_bins == 80
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 8
        assert config.hidden_size == 512
        assert config.intermediate_size == 2048

    def test_config_attribute_map(self):
        """Test attribute mapping works correctly"""
        config = AudioFlamingo3EncoderConfig()
        # Check attribute mapping - d_model should map to hidden_size
        assert config.d_model == config.hidden_size
        assert config.encoder_layers == config.num_hidden_layers
        assert config.encoder_attention_heads == config.num_attention_heads

    def test_config_model_type(self):
        """Test model_type attribute"""
        config = AudioFlamingo3EncoderConfig()
        assert config.model_type == "audioflamingo3_encoder"


class TestAudioFlamingo3ConfigMS:
    def test_import_config(self):
        """Test that AudioFlamingo3Config can be imported"""
        assert AudioFlamingo3Config is not None

    def test_default_config_creation(self):
        """Test creating config with default values"""
        config = AudioFlamingo3Config()
        assert config.audio_token_id == 151669
        assert config.projector_hidden_act == "gelu"
        assert config.projector_bias is True
        assert hasattr(config, 'audio_config')
        assert hasattr(config, 'text_config')

    def test_custom_config_creation(self):
        """Test creating config with custom values"""
        audio_config = AudioFlamingo3EncoderConfig(
            num_hidden_layers=4,  # Small for testing
            hidden_size=256,
        )
        config = AudioFlamingo3Config(
            audio_config=audio_config,
            audio_token_id=999999,
            projector_hidden_act="relu",
            projector_bias=False,
        )
        assert config.audio_token_id == 999999
        assert config.projector_hidden_act == "relu"
        assert config.projector_bias is False
        assert config.audio_config.num_hidden_layers == 4
        assert config.audio_config.hidden_size == 256

    def test_config_with_dict_audio_config(self):
        """Test creating config with audio_config as dict"""
        config = AudioFlamingo3Config(
            audio_config={
                "num_hidden_layers": 2,
                "hidden_size": 128,
            }
        )
        assert config.audio_config.num_hidden_layers == 2
        assert config.audio_config.hidden_size == 128

    def test_config_model_type(self):
        """Test model_type attribute"""
        config = AudioFlamingo3Config()
        assert config.model_type == "audioflamingo3"

    def test_config_sub_configs(self):
        """Test sub_configs attribute"""
        config = AudioFlamingo3Config()
        assert hasattr(config, 'sub_configs')
        assert "audio_config" in config.sub_configs
        assert "text_config" in config.sub_configs


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
