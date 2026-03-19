"""Autoformer PyTorch configuration tests."""

import sys
import os

import pytest
import torch

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_autoformer import AutoformerConfig


class TestAutoformerConfig:
    """Tests for AutoformerConfig."""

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
        assert config.encoder_attention_heads == 4
        assert config.decoder_attention_heads == 4

    def test_config_attribute_map(self):
        """Test that attribute_map works correctly."""
        config = AutoformerConfig(prediction_length=24)
        # Test attribute mapping
        assert hasattr(config, 'attribute_map')
        assert "hidden_size" in config.attribute_map
        assert config.attribute_map["hidden_size"] == "d_model"

    def test_config_number_of_features(self):
        """Test _number_of_features property."""
        config = AutoformerConfig(
            prediction_length=24,
            input_size=1,
            num_time_features=4,
            num_static_categorical_features=0,
            num_static_real_features=0,
        )
        # feature_size = input_size * len(lags_sequence) + _number_of_features
        # _number_of_features = sum(embedding_dimension) + num_dynamic_real_features + num_time_features + num_static_real_features + input_size * 2
        num_features = config._number_of_features
        assert num_features > 0
        # embedding_dimension should be [0] when no categorical features
        assert config.embedding_dimension == [0]

    def test_config_with_categorical_features(self):
        """Test config with categorical features."""
        config = AutoformerConfig(
            prediction_length=24,
            num_static_categorical_features=2,
            cardinality=[10, 20],
            embedding_dimension=[5, 10],
        )
        assert config.num_static_categorical_features == 2
        assert config.cardinality == [10, 20]
        assert config.embedding_dimension == [5, 10]

    def test_config_cardinality_validation(self):
        """Test cardinality validation."""
        with pytest.raises(ValueError):
            AutoformerConfig(
                prediction_length=24,
                num_static_categorical_features=2,
                cardinality=[10],  # Should have 2 elements
                embedding_dimension=[5, 10],
            )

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

            # Load and verify
            with open(config_path, "r") as f:
                loaded_dict = json.load(f)
            assert loaded_dict["prediction_length"] == 24
            assert loaded_dict["d_model"] == 128

    def test_config_from_pretrained(self):
        """Test loading config from pretrained."""
        import tempfile
        import json

        config = AutoformerConfig(prediction_length=24, d_model=64)

        with tempfile.TemporaryDirectory() as tmpdir:
            config.save_pretrained(tmpdir)
            loaded_config = AutoformerConfig.from_pretrained(tmpdir)
            assert loaded_config.prediction_length == 24
            assert loaded_config.d_model == 64

    def test_config_feature_size_calculation(self):
        """Test feature_size calculation."""
        config = AutoformerConfig(
            prediction_length=24,
            input_size=1,
            lags_sequence=[1, 2, 3],
            num_time_features=4,
        )
        # feature_size = input_size * len(lags_sequence) + _number_of_features
        expected_feature_size = 1 * 3 + config._number_of_features
        assert config.feature_size == expected_feature_size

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

    def test_config_distribution_output(self):
        """Test distribution_output configuration."""
        config = AutoformerConfig(
            prediction_length=24,
            distribution_output="student_t",
        )
        assert config.distribution_output == "student_t"

        config_normal = AutoformerConfig(
            prediction_length=24,
            distribution_output="normal",
        )
        assert config_normal.distribution_output == "normal"

        config_nb = AutoformerConfig(
            prediction_length=24,
            distribution_output="negative_binomial",
        )
        assert config_nb.distribution_output == "negative_binomial"
