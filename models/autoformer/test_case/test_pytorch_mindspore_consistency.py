# Copyright 2025 Autoformer PyTorch vs MindSpore consistency tests
import sys
import os
import importlib.util
import pytest
import numpy as np

# Add both paths
decoupling_code_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "decoupling_code"))
mindspore_code_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mindspore_code"))
if decoupling_code_path not in sys.path:
    sys.path.insert(0, decoupling_code_path)

# Import PyTorch modules
import configuration_autoformer as pt_config
import modeling_autoformer as pt_modeling
import utils as pt_utils

# Try to import MindSpore modules
try:
    import mindspore
    from mindspore import mint

    def _load_module(module_name, file_path):
        spec = importlib.util.spec_from_file_location(module_name, file_path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    ms_utils = _load_module("autoformer_ms_utils", os.path.join(mindspore_code_path, "utils.py"))
    # Ensure intra-module import `import utils` resolves to mindspore utils.
    sys.modules["utils"] = ms_utils
    ms_config = _load_module(
        "autoformer_ms_configuration_autoformer",
        os.path.join(mindspore_code_path, "configuration_autoformer.py"),
    )
    ms_modeling = _load_module(
        "autoformer_ms_modeling_autoformer",
        os.path.join(mindspore_code_path, "modeling_autoformer.py"),
    )
    MINDSPORE_AVAILABLE = True
except ImportError:
    MINDSPORE_AVAILABLE = False

# PyTorch classes
PTAutoformerConfig = pt_config.AutoformerConfig
PTAutoformerModel = pt_modeling.AutoformerModel
PTAutoformerForPrediction = pt_modeling.AutoformerForPrediction

# MindSpore classes (if available)
if MINDSPORE_AVAILABLE:
    MSAutoformerConfig = ms_config.AutoformerConfig
    MSAutoformerModel = ms_modeling.AutoformerModel
    MSAutoformerForPrediction = ms_modeling.AutoformerForPrediction


@pytest.mark.consistency
class TestConfigConsistency:
    """Test that PyTorch and MindSpore configs are compatible"""

    def test_config_attributes_match(self):
        """Test that config attributes are consistent between PT and MS"""
        if not MINDSPORE_AVAILABLE:
            pytest.skip("MindSpore not available")

        pt_cfg = PTAutoformerConfig(prediction_length=24)
        ms_cfg = MSAutoformerConfig(prediction_length=24)

        # Check key attributes match
        assert pt_cfg.prediction_length == ms_cfg.prediction_length
        assert pt_cfg.d_model == ms_cfg.d_model
        assert pt_cfg.encoder_layers == ms_cfg.encoder_layers
        assert pt_cfg.decoder_layers == ms_cfg.decoder_layers
        assert pt_cfg.encoder_attention_heads == ms_cfg.encoder_attention_heads
        assert pt_cfg.lags_sequence == ms_cfg.lags_sequence
        assert pt_cfg.scaling == ms_cfg.scaling

    def test_feature_size_calculation_consistency(self):
        """Test feature_size calculation is consistent"""
        if not MINDSPORE_AVAILABLE:
            pytest.skip("MindSpore not available")

        pt_cfg = PTAutoformerConfig(
            prediction_length=24,
            input_size=1,
            num_time_features=4,
        )
        ms_cfg = MSAutoformerConfig(
            prediction_length=24,
            input_size=1,
            num_time_features=4,
        )

        assert pt_cfg.feature_size == ms_cfg.feature_size


@pytest.mark.consistency
class TestModelOutputShapes:
    """Test that model output shapes are consistent"""

    def test_encoder_output_shapes(self):
        """Test encoder output shapes match"""
        if not MINDSPORE_AVAILABLE:
            pytest.skip("MindSpore not available")

        import torch

        batch_size = 2
        seq_len = 20
        d_model = 64
        feature_size = 16

        config_pt = PTAutoformerConfig(
            prediction_length=12,
            context_length=20,
            d_model=d_model,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            feature_size=feature_size,
        )
        config_ms = MSAutoformerConfig(
            prediction_length=12,
            context_length=20,
            d_model=d_model,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            feature_size=feature_size,
        )

        # Initialize models
        pt_encoder = pt_modeling.AutoformerEncoder(config_pt)
        ms_encoder = ms_modeling.AutoformerEncoder(config_ms)

        # Create inputs
        pt_inputs = torch.randn(batch_size, seq_len, feature_size)
        ms_inputs = mindspore.Tensor(np.random.randn(batch_size, seq_len, feature_size).astype(np.float32))

        # Forward pass
        pt_output = pt_encoder(inputs_embeds=pt_inputs)
        ms_output = ms_encoder(inputs_embeds=ms_inputs)

        # Check shapes match
        assert pt_output.last_hidden_state.shape == ms_output.last_hidden_state.shape

    def test_model_output_shapes(self):
        """Test full model output shapes match"""
        if not MINDSPORE_AVAILABLE:
            pytest.skip("MindSpore not available")

        import torch

        batch_size = 2
        past_length = 27
        prediction_length = 12

        config_pt = PTAutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        config_ms = MSAutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )

        # Initialize models
        pt_model = PTAutoformerModel(config_pt)
        ms_model = MSAutoformerModel(config_ms)

        # Create inputs
        pt_past_values = torch.randn(batch_size, past_length, 1)
        pt_past_time_features = torch.randn(batch_size, past_length, 4)
        pt_past_observed_mask = torch.ones(batch_size, past_length, 1)
        pt_future_values = torch.randn(batch_size, prediction_length, 1)
        pt_future_time_features = torch.randn(batch_size, prediction_length, 4)

        ms_past_values = mindspore.Tensor(np.random.randn(batch_size, past_length, 1).astype(np.float32))
        ms_past_time_features = mindspore.Tensor(np.random.randn(batch_size, past_length, 4).astype(np.float32))
        ms_past_observed_mask = mindspore.Tensor(np.ones((batch_size, past_length, 1)).astype(np.float32))
        ms_future_values = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 1).astype(np.float32))
        ms_future_time_features = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 4).astype(np.float32))

        # Forward pass
        pt_output = pt_model(
            past_values=pt_past_values,
            past_time_features=pt_past_time_features,
            past_observed_mask=pt_past_observed_mask,
            future_values=pt_future_values,
            future_time_features=pt_future_time_features,
        )
        ms_output = ms_model(
            past_values=ms_past_values,
            past_time_features=ms_past_time_features,
            past_observed_mask=ms_past_observed_mask,
            future_values=ms_future_values,
            future_time_features=ms_future_time_features,
        )

        # Check shapes match
        assert pt_output.last_hidden_state.shape == ms_output.last_hidden_state.shape
        assert pt_output.trend.shape == ms_output.trend.shape
        assert pt_output.loc.shape == ms_output.loc.shape
        assert pt_output.scale.shape == ms_output.scale.shape


@pytest.mark.consistency
class TestPredictionConsistency:
    """Test prediction model consistency"""

    def test_prediction_output_shapes(self):
        """Test prediction model output shapes match"""
        if not MINDSPORE_AVAILABLE:
            pytest.skip("MindSpore not available")

        import torch

        batch_size = 2
        past_length = 27
        prediction_length = 12

        config_pt = PTAutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
            distribution_output="normal",
        )
        config_ms = MSAutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
            distribution_output="normal",
        )

        # Initialize models
        pt_model = PTAutoformerForPrediction(config_pt)
        ms_model = MSAutoformerForPrediction(config_ms)

        # Create inputs
        pt_past_values = torch.randn(batch_size, past_length, 1)
        pt_past_time_features = torch.randn(batch_size, past_length, 4)
        pt_past_observed_mask = torch.ones(batch_size, past_length, 1)
        pt_future_values = torch.randn(batch_size, prediction_length, 1)
        pt_future_time_features = torch.randn(batch_size, prediction_length, 4)

        ms_past_values = mindspore.Tensor(np.random.randn(batch_size, past_length, 1).astype(np.float32))
        ms_past_time_features = mindspore.Tensor(np.random.randn(batch_size, past_length, 4).astype(np.float32))
        ms_past_observed_mask = mindspore.Tensor(np.ones((batch_size, past_length, 1)).astype(np.float32))
        ms_future_values = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 1).astype(np.float32))
        ms_future_time_features = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 4).astype(np.float32))

        # Forward pass
        pt_output = pt_model(
            past_values=pt_past_values,
            past_time_features=pt_past_time_features,
            past_observed_mask=pt_past_observed_mask,
            future_values=pt_future_values,
            future_time_features=pt_future_time_features,
        )
        ms_output = ms_model(
            past_values=ms_past_values,
            past_time_features=ms_past_time_features,
            past_observed_mask=ms_past_observed_mask,
            future_values=ms_future_values,
            future_time_features=ms_future_time_features,
        )

        # Check output types and shapes
        assert type(pt_output).__name__ == type(ms_output).__name__
        assert pt_output.params.shape == ms_output.params.shape


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "consistency"])
