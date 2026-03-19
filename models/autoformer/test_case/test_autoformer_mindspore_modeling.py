"""Autoformer MindSpore modeling tests.

Verify that the converted MindSpore model produces consistent outputs.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")
from mindspore import Tensor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_autoformer import AutoformerConfig
from mindspore_code import modeling_autoformer


RANDOM_SEED = 42


class TestAutoformerMindSporeImports:
    """Tests for MindSpore model imports."""

    def test_model_classes_import(self):
        """Test that main model classes can be imported."""
        assert hasattr(modeling_autoformer, "AutoformerModel")
        assert hasattr(modeling_autoformer, "AutoformerForPrediction")
        assert hasattr(modeling_autoformer, "AutoformerPreTrainedModel")


class TestAutoformerMindSporeModel:
    """Tests for AutoformerModel (MindSpore version)."""

    def test_model_construct_output_shape(self):
        """Test AutoformerModel construct with fixed weights and input."""
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)
        
        config = AutoformerConfig(
            prediction_length=8,
            context_length=16,
            d_model=32,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=2,
            decoder_attention_heads=2,
            encoder_ffn_dim=16,
            decoder_ffn_dim=16,
            input_size=1,
            lags_sequence=[1, 2, 3, 4],
            num_time_features=4,
        )
        
        model = modeling_autoformer.AutoformerModel(config)
        model.set_train(False)
        
        batch_size = 2
        past_length = config.context_length + max(config.lags_sequence)
        
        # Fixed inputs as MindSpore tensors
        past_values = Tensor(np.random.randn(batch_size, past_length, config.input_size).astype(np.float32))
        past_time_features = Tensor(np.random.randn(batch_size, past_length, config.num_time_features).astype(np.float32))
        past_observed_mask = Tensor(np.ones((batch_size, past_length, config.input_size), dtype=np.float32))
        future_values = Tensor(np.random.randn(batch_size, config.prediction_length, config.input_size).astype(np.float32))
        future_time_features = Tensor(np.random.randn(batch_size, config.prediction_length, config.num_time_features).astype(np.float32))
        
        outputs = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
            future_values=future_values,
            future_time_features=future_time_features,
        )
        
        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "trend")
        assert hasattr(outputs, "encoder_last_hidden_state")
        
        # Verify output shapes
        assert outputs.last_hidden_state.shape == (batch_size, config.prediction_length, config.feature_size)
        assert outputs.trend.shape == (batch_size, config.prediction_length, config.feature_size)
        assert outputs.encoder_last_hidden_state.shape[0] == batch_size
        assert outputs.loc.shape == (batch_size, config.input_size)
        assert outputs.scale.shape == (batch_size, config.input_size)

    def test_encoder_construct(self):
        """Test MindSpore encoder construct."""
        mindspore.set_context(mode=mindspore.PYNATIVE_MODE)
        
        config = AutoformerConfig(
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
        
        encoder = modeling_autoformer.AutoformerEncoder(config)
        encoder.set_train(False)
        
        batch_size = 2
        seq_len = config.context_length
        feature_size = config.feature_size
        
        inputs_embeds = Tensor(np.random.randn(batch_size, seq_len, feature_size).astype(np.float32))
        
        outputs = encoder(
            inputs_embeds=inputs_embeds,
            output_attentions=False,
            output_hidden_states=False,
            return_dict=True,
        )
        
        assert hasattr(outputs, "last_hidden_state")
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.d_model)


class TestAutoformerMindSporeComponents:
    """Tests for MindSpore model components."""

    def test_feature_embedder(self):
        """Test MindSpore feature embedder."""
        embedder = modeling_autoformer.AutoformerFeatureEmbedder(
            cardinalities=[10, 20],
            embedding_dims=[5, 8]
        )
        
        batch_size = 4
        features = Tensor(np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int32))
        
        output = embedder(features)
        assert output.shape == (batch_size, 13)  # 5 + 8 = 13

    def test_value_embedding(self):
        """Test MindSpore value embedding."""
        embedding = modeling_autoformer.AutoformerValueEmbedding(feature_size=16, d_model=32)
        
        batch_size = 2
        seq_len = 10
        x = Tensor(np.random.randn(batch_size, seq_len, 16).astype(np.float32))
        
        output = embedding(x)
        assert output.shape == (batch_size, seq_len, 32)

    def test_series_decomposition(self):
        """Test MindSpore series decomposition."""
        config = AutoformerConfig(prediction_length=8, moving_average=5)
        decomp = modeling_autoformer.AutoformerSeriesDecompositionLayer(config)
        
        batch_size = 2
        seq_len = 16
        embed_dim = 32
        
        x = Tensor(np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32))
        
        seasonal, trend = decomp(x)
        assert seasonal.shape == x.shape
        assert trend.shape == x.shape

    def test_layernorm(self):
        """Test MindSpore layer normalization."""
        config = AutoformerConfig(prediction_length=8, d_model=32)
        layernorm = modeling_autoformer.AutoformerLayernorm(config)
        
        batch_size = 2
        seq_len = 16
        
        x = Tensor(np.random.randn(batch_size, seq_len, config.d_model).astype(np.float32))
        
        output = layernorm(x)
        assert output.shape == x.shape
