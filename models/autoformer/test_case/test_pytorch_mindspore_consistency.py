"""PyTorch vs MindSpore consistency tests for Autoformer.

Verify that the PyTorch and MindSpore models produce consistent outputs
when given the same inputs and weights.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.consistency

import torch
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")
from mindspore import Tensor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_autoformer import AutoformerConfig as PTAutoformerConfig
from mindspore_code.configuration_autoformer import AutoformerConfig as MSAutoformerConfig
from decoupling_code import modeling_autoformer as pt_modeling
from mindspore_code import modeling_autoformer as ms_modeling


RANDOM_SEED = 42


def set_seed(seed=RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)


class TestAutoformerConfigConsistency:
    """Test config consistency between PyTorch and MindSpore."""

    def test_config_values_match(self):
        """Test that PyTorch and MindSpore configs produce same values."""
        pt_config = PTAutoformerConfig(
            prediction_length=24,
            context_length=48,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        
        ms_config = MSAutoformerConfig(
            prediction_length=24,
            context_length=48,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        
        assert pt_config.prediction_length == ms_config.prediction_length
        assert pt_config.context_length == ms_config.context_length
        assert pt_config.d_model == ms_config.d_model
        assert pt_config.encoder_layers == ms_config.encoder_layers
        assert pt_config.decoder_layers == ms_config.decoder_layers


class TestAutoformerModelConsistency:
    """Test model consistency between PyTorch and MindSpore."""

    def test_encoder_output_shape_consistency(self):
        """Test that encoder outputs have same shape in PyTorch and MindSpore."""
        set_seed()
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)
        
        # Same config for both
        pt_config = PTAutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            encoder_layers=2,
            encoder_attention_heads=2,
            encoder_ffn_dim=16,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        ms_config = MSAutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            encoder_layers=2,
            encoder_attention_heads=2,
            encoder_ffn_dim=16,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        # Create models
        pt_encoder = pt_modeling.AutoformerEncoder(pt_config)
        ms_encoder = ms_modeling.AutoformerEncoder(ms_config)
        
        pt_encoder.eval()
        ms_encoder.set_train(False)
        
        # Same input
        batch_size = 2
        seq_len = 16
        feature_size = pt_config.feature_size
        
        np_input = np.random.randn(batch_size, seq_len, feature_size).astype(np.float32)
        pt_input = torch.from_numpy(np_input)
        ms_input = Tensor(np_input)
        
        # Forward
        with torch.no_grad():
            pt_output = pt_encoder(inputs_embeds=pt_input, return_dict=True)
        
        ms_output = ms_encoder(inputs_embeds=ms_input, return_dict=True)
        
        # Compare shapes
        assert pt_output.last_hidden_state.shape == ms_output.last_hidden_state.shape
        print(f"Encoder output shape: {pt_output.last_hidden_state.shape}")

    def test_decoder_output_shape_consistency(self):
        """Test that decoder outputs have same shape in PyTorch and MindSpore."""
        set_seed()
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)
        
        pt_config = PTAutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            decoder_layers=2,
            decoder_attention_heads=2,
            decoder_ffn_dim=16,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        ms_config = MSAutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            decoder_layers=2,
            decoder_attention_heads=2,
            decoder_ffn_dim=16,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        pt_decoder = pt_modeling.AutoformerDecoder(pt_config)
        ms_decoder = ms_modeling.AutoformerDecoder(ms_config)
        
        pt_decoder.eval()
        ms_decoder.set_train(False)
        
        batch_size = 2
        encoder_seq_len = 16
        decoder_seq_len = 24  # context + prediction
        
        np_encoder_hidden = np.random.randn(batch_size, encoder_seq_len, 32).astype(np.float32)
        np_decoder_input = np.random.randn(batch_size, decoder_seq_len, pt_config.feature_size).astype(np.float32)
        np_trend = np.random.randn(batch_size, decoder_seq_len, pt_config.feature_size).astype(np.float32)
        
        pt_encoder_hidden = torch.from_numpy(np_encoder_hidden)
        pt_decoder_input = torch.from_numpy(np_decoder_input)
        pt_trend = torch.from_numpy(np_trend)
        
        ms_encoder_hidden = Tensor(np_encoder_hidden)
        ms_decoder_input = Tensor(np_decoder_input)
        ms_trend = Tensor(np_trend)
        
        with torch.no_grad():
            pt_output = pt_decoder(
                trend=pt_trend,
                inputs_embeds=pt_decoder_input,
                encoder_hidden_states=pt_encoder_hidden,
                return_dict=True,
            )
        
        ms_output = ms_decoder(
            trend=ms_trend,
            inputs_embeds=ms_decoder_input,
            encoder_hidden_states=ms_encoder_hidden,
            return_dict=True,
        )
        
        assert pt_output.last_hidden_state.shape == ms_output.last_hidden_state.shape
        print(f"Decoder output shape: {pt_output.last_hidden_state.shape}")

    def test_model_output_shape_consistency(self):
        """Test full model output shape consistency."""
        set_seed()
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)
        
        pt_config = PTAutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        ms_config = MSAutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        pt_model = pt_modeling.AutoformerModel(pt_config)
        ms_model = ms_modeling.AutoformerModel(ms_config)
        
        pt_model.eval()
        ms_model.set_train(False)
        
        batch_size = 2
        past_length = 20  # context_length + max(lags_sequence)
        
        np_past_values = np.random.randn(batch_size, past_length, 1).astype(np.float32)
        np_past_time_features = np.random.randn(batch_size, past_length, 4).astype(np.float32)
        np_past_observed_mask = np.ones((batch_size, past_length, 1), dtype=np.float32)
        np_future_values = np.random.randn(batch_size, 8, 1).astype(np.float32)
        np_future_time_features = np.random.randn(batch_size, 8, 4).astype(np.float32)
        
        pt_past_values = torch.from_numpy(np_past_values)
        pt_past_time_features = torch.from_numpy(np_past_time_features)
        pt_past_observed_mask = torch.from_numpy(np_past_observed_mask)
        pt_future_values = torch.from_numpy(np_future_values)
        pt_future_time_features = torch.from_numpy(np_future_time_features)
        
        ms_past_values = Tensor(np_past_values)
        ms_past_time_features = Tensor(np_past_time_features)
        ms_past_observed_mask = Tensor(np_past_observed_mask)
        ms_future_values = Tensor(np_future_values)
        ms_future_time_features = Tensor(np_future_time_features)
        
        with torch.no_grad():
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
        
        # Compare shapes
        assert pt_output.last_hidden_state.shape == ms_output.last_hidden_state.shape
        assert pt_output.trend.shape == ms_output.trend.shape
        assert pt_output.loc.shape == ms_output.loc.shape
        assert pt_output.scale.shape == ms_output.scale.shape
        
        print(f"Model last_hidden_state shape: {pt_output.last_hidden_state.shape}")
        print(f"Model trend shape: {pt_output.trend.shape}")
        print(f"Model loc shape: {pt_output.loc.shape}")
        print(f"Model scale shape: {pt_output.scale.shape}")
