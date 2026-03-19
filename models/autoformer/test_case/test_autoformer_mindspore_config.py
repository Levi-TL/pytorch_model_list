"""Autoformer MindSpore configuration tests."""

import sys
import os

import pytest

mindspore = pytest.importorskip("mindspore")

pytestmark = pytest.mark.mindspore

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_autoformer import AutoformerConfig


class TestAutoformerConfigMS:
    """Tests for AutoformerConfig MindSpore version."""

    def test_config_import(self):
        """Test that config can be imported."""
        assert AutoformerConfig is not None

    def test_config_default_init(self):
        """Test config initialization with default values."""
        config = AutoformerConfig(prediction_length=24)
        assert config.prediction_length == 24
        assert config.d_model == 64
        assert config.encoder_layers == 2
        assert config.decoder_layers == 2
        assert config.encoder_attention_heads == 2
        assert config.decoder_attention_heads == 2
        assert config.activation_function == "gelu"

    def test_config_custom_init(self):
        """Test config initialization with custom values."""
        config = AutoformerConfig(
            prediction_length=48,
            context_length=96,
            d_model=128,
            encoder_layers=4,
            decoder_layers=4,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
        )
        assert config.prediction_length == 48
        assert config.context_length == 96
        assert config.d_model == 128
        assert config.encoder_layers == 4
        assert config.decoder_layers == 4

    def test_config_attribute_map(self):
        """Test that attribute_map works correctly."""
        config = AutoformerConfig(prediction_length=24)
        assert hasattr(config, 'attribute_map')
        assert "hidden_size" in config.attribute_map
        assert config.attribute_map["hidden_size"] == "d_model"

    def test_config_save_and_load(self):
        """Test saving and loading config."""
        import tempfile
        import json

        config = AutoformerConfig(
            prediction_length=24,
            d_model=128,
            encoder_layers=4,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            config_path = os.path.join(tmpdir, "config.json")
            assert os.path.exists(config_path)

            with open(config_path, "r") as f:
                loaded_dict = json.load(f)
            assert loaded_dict["prediction_length"] == 24
            assert loaded_dict["d_model"] == 128

    def test_config_from_pretrained(self):
        """Test loading config from pretrained."""
        import tempfile

        config = AutoformerConfig(prediction_length=24, d_model=64)

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            loaded_config = AutoformerConfig.from_pretrained(tmpdir)
            assert loaded_config.prediction_length == 24
            assert loaded_config.d_model == 64

    def test_config_autoformer_specific_params(self):
        """Test Autoformer-specific parameters."""
        config = AutoformerConfig(
            prediction_length=24,
            label_length=10,
            moving_average=25,
            autocorrelation_factor=3,
        )
        assert config.label_length == 10
        assert config.moving_average == 25
        assert config.autocorrelation_factor == 3
