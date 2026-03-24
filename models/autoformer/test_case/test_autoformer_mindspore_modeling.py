# Copyright 2025 Autoformer MindSpore modeling and config tests
import sys
import os
import math
import numpy as np
import pytest

# Add mindspore_code to path
mindspore_code_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "mindspore_code"))
if mindspore_code_path not in sys.path:
    sys.path.insert(0, mindspore_code_path)

try:
    import mindspore
    from mindspore import mint
    MINDSPORE_AVAILABLE = True
except ImportError:
    MINDSPORE_AVAILABLE = False
    pytest.skip("MindSpore not available", allow_module_level=True)

# Import directly from the modules
import configuration_autoformer
import modeling_autoformer
import utils

AutoformerConfig = configuration_autoformer.AutoformerConfig
AutoformerModel = modeling_autoformer.AutoformerModel
AutoformerForPrediction = modeling_autoformer.AutoformerForPrediction
AutoformerPreTrainedModel = modeling_autoformer.AutoformerPreTrainedModel
AutoformerEncoder = modeling_autoformer.AutoformerEncoder
AutoformerDecoder = modeling_autoformer.AutoformerDecoder
AutoformerAttention = modeling_autoformer.AutoformerAttention
AutoformerEncoderLayer = modeling_autoformer.AutoformerEncoderLayer
AutoformerDecoderLayer = modeling_autoformer.AutoformerDecoderLayer
AutoformerSeriesDecompositionLayer = modeling_autoformer.AutoformerSeriesDecompositionLayer
AutoformerSinusoidalPositionalEmbedding = modeling_autoformer.AutoformerSinusoidalPositionalEmbedding
AutoformerValueEmbedding = modeling_autoformer.AutoformerValueEmbedding
AutoformerFeatureEmbedder = modeling_autoformer.AutoformerFeatureEmbedder
AutoformerStdScaler = modeling_autoformer.AutoformerStdScaler
AutoformerMeanScaler = modeling_autoformer.AutoformerMeanScaler
AutoformerNOPScaler = modeling_autoformer.AutoformerNOPScaler
BaseModelOutput = utils.BaseModelOutput
AutoformerModelOutput = utils.AutoformerModelOutput
AutoFormerDecoderOutput = utils.AutoFormerDecoderOutput
Seq2SeqTSPredictionOutput = utils.Seq2SeqTSPredictionOutput


@pytest.mark.mindspore
class TestAutoformerConfig:
    """Tests for AutoformerConfig"""

    def test_default_config(self):
        """Test default configuration values"""
        config = AutoformerConfig(prediction_length=24)
        assert config.prediction_length == 24
        assert config.context_length == 24
        assert config.d_model == 64
        assert config.encoder_layers == 2
        assert config.decoder_layers == 2

    def test_custom_config(self):
        """Test custom configuration values"""
        config = AutoformerConfig(
            prediction_length=48,
            context_length=96,
            d_model=128,
            encoder_layers=4,
            decoder_layers=4,
        )
        assert config.prediction_length == 48
        assert config.context_length == 96
        assert config.d_model == 128


@pytest.mark.mindspore
class TestAutoformerSeriesDecomposition:
    """Tests for AutoformerSeriesDecompositionLayer"""

    def test_decomposition_construct(self):
        """Test series decomposition construct"""
        batch_size = 2
        seq_len = 20
        hidden_size = 64

        config = AutoformerConfig(prediction_length=12, d_model=hidden_size, moving_average=5)
        decomp = AutoformerSeriesDecompositionLayer(config)
        x = mindspore.Tensor(np.random.randn(batch_size, seq_len, hidden_size).astype(np.float32))

        seasonal, trend = decomp(x)

        assert seasonal.shape == (batch_size, seq_len, hidden_size)
        assert trend.shape == (batch_size, seq_len, hidden_size)


@pytest.mark.mindspore
class TestAutoformerValueEmbedding:
    """Tests for AutoformerValueEmbedding"""

    def test_value_embedding_construct(self):
        """Test value embedding construct"""
        batch_size = 2
        seq_len = 10
        feature_size = 16
        d_model = 64

        embedding = AutoformerValueEmbedding(feature_size=feature_size, d_model=d_model)
        x = mindspore.Tensor(np.random.randn(batch_size, seq_len, feature_size).astype(np.float32))

        output = embedding(x)

        assert output.shape == (batch_size, seq_len, d_model)


@pytest.mark.mindspore
class TestAutoformerSinusoidalPositionalEmbedding:
    """Tests for AutoformerSinusoidalPositionalEmbedding"""

    def test_positional_embedding_construct(self):
        """Test positional embedding construct"""
        num_positions = 100
        embedding_dim = 64

        pos_emb = AutoformerSinusoidalPositionalEmbedding(num_positions, embedding_dim)
        input_shape = (2, 20)  # batch_size=2, seq_len=20

        output = pos_emb(input_shape)

        assert output.shape == (2, 20, embedding_dim)


@pytest.mark.mindspore
class TestAutoformerFeatureEmbedder:
    """Tests for AutoformerFeatureEmbedder"""

    def test_feature_embedder_construct(self):
        """Test feature embedder construct"""
        batch_size = 2
        num_features = 3
        cardinalities = [10, 20, 5]
        embedding_dims = [8, 16, 4]

        embedder = AutoformerFeatureEmbedder(cardinalities=cardinalities, embedding_dims=embedding_dims)
        features = mindspore.Tensor(np.random.randint(0, 5, (batch_size, num_features)).astype(np.int32))

        output = embedder(features)

        expected_dim = sum(embedding_dims)
        assert output.shape == (batch_size, expected_dim)


@pytest.mark.mindspore
class TestAutoformerScaler:
    """Tests for Autoformer scalers"""

    def test_nop_scaler_construct(self):
        """Test nop scaler construct"""
        batch_size = 2
        seq_len = 10
        num_channels = 1

        config = AutoformerConfig(prediction_length=12)
        scaler = AutoformerNOPScaler(config)
        data = mindspore.Tensor(np.random.randn(batch_size, seq_len, num_channels).astype(np.float32))

        scaled_data, loc, scale = scaler(data)

        assert scaled_data.shape == (batch_size, seq_len, num_channels)


@pytest.mark.mindspore
class TestAutoformerAttention:
    """Tests for AutoformerAttention"""

    def test_attention_construct(self):
        """Test attention construct"""
        batch_size = 2
        seq_len = 10
        embed_dim = 64
        num_heads = 4

        attention = AutoformerAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            autocorrelation_factor=3,
        )
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, embed_dim).astype(np.float32))

        output, attn_weights = attention(hidden_states)

        assert output.shape == (batch_size, seq_len, embed_dim)


@pytest.mark.mindspore
class TestAutoformerEncoderLayer:
    """Tests for AutoformerEncoderLayer"""

    def test_encoder_layer_construct(self):
        """Test encoder layer construct"""
        batch_size = 2
        seq_len = 10
        d_model = 64

        config = AutoformerConfig(
            prediction_length=12,
            d_model=d_model,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            activation_function="gelu",
        )
        encoder_layer = AutoformerEncoderLayer(config)
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, d_model).astype(np.float32))
        attention_mask = None

        output, = encoder_layer(hidden_states, attention_mask)

        assert output.shape == (batch_size, seq_len, d_model)


@pytest.mark.mindspore
class TestAutoformerDecoderLayer:
    """Tests for AutoformerDecoderLayer"""

    def test_decoder_layer_construct(self):
        """Test decoder layer construct"""
        batch_size = 2
        seq_len = 10
        d_model = 64

        config = AutoformerConfig(
            prediction_length=12,
            d_model=d_model,
            decoder_attention_heads=4,
            decoder_ffn_dim=128,
            feature_size=16,
            activation_function="gelu",
        )
        decoder_layer = AutoformerDecoderLayer(config, layer_idx=0)
        hidden_states = mindspore.Tensor(np.random.randn(batch_size, seq_len, d_model).astype(np.float32))

        output, = decoder_layer(hidden_states)

        assert output[0].shape == (batch_size, seq_len, d_model)
        assert output[1].shape == (batch_size, seq_len, config.feature_size)


@pytest.mark.mindspore
class TestAutoformerEncoder:
    """Tests for AutoformerEncoder"""

    def test_encoder_construct(self):
        """Test encoder construct"""
        batch_size = 2
        seq_len = 20
        d_model = 64
        feature_size = 16

        config = AutoformerConfig(
            prediction_length=12,
            context_length=20,
            d_model=d_model,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=128,
            feature_size=feature_size,
        )
        encoder = AutoformerEncoder(config)
        inputs_embeds = mindspore.Tensor(np.random.randn(batch_size, seq_len, feature_size).astype(np.float32))

        output = encoder(inputs_embeds=inputs_embeds)

        assert isinstance(output, BaseModelOutput)
        assert output.last_hidden_state.shape == (batch_size, seq_len, d_model)


@pytest.mark.mindspore
class TestAutoformerDecoder:
    """Tests for AutoformerDecoder"""

    def test_decoder_construct(self):
        """Test decoder construct"""
        batch_size = 2
        seq_len = 12
        d_model = 64
        feature_size = 16

        config = AutoformerConfig(
            prediction_length=12,
            context_length=20,
            label_length=10,
            d_model=d_model,
            decoder_layers=2,
            decoder_attention_heads=4,
            decoder_ffn_dim=128,
            feature_size=feature_size,
        )
        decoder = AutoformerDecoder(config)
        inputs_embeds = mindspore.Tensor(np.random.randn(batch_size, seq_len, feature_size).astype(np.float32))
        trend = mindspore.Tensor(np.random.randn(batch_size, seq_len, feature_size).astype(np.float32))

        output = decoder(inputs_embeds=inputs_embeds, trend=trend)

        assert isinstance(output, AutoFormerDecoderOutput)
        assert output.last_hidden_state.shape == (batch_size, seq_len, feature_size)
        assert output.trend.shape == (batch_size, seq_len, feature_size)


@pytest.mark.mindspore
class TestAutoformerModel:
    """Tests for AutoformerModel"""

    def test_model_construct(self):
        """Test model construct"""
        batch_size = 2
        past_length = 27
        prediction_length = 12

        config = AutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        model = AutoformerModel(config)

        past_values = mindspore.Tensor(np.random.randn(batch_size, past_length, 1).astype(np.float32))
        past_time_features = mindspore.Tensor(np.random.randn(batch_size, past_length, 4).astype(np.float32))
        past_observed_mask = mindspore.Tensor(np.ones((batch_size, past_length, 1)).astype(np.float32))
        future_values = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 1).astype(np.float32))
        future_time_features = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 4).astype(np.float32))

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
            future_values=future_values,
            future_time_features=future_time_features,
        )

        assert isinstance(output, AutoformerModelOutput)
        assert output.last_hidden_state is not None
        assert output.trend is not None
        assert output.loc is not None
        assert output.scale is not None


@pytest.mark.mindspore
class TestAutoformerForPrediction:
    """Tests for AutoformerForPrediction"""

    def test_prediction_construct_with_labels(self):
        """Test prediction construct with labels"""
        batch_size = 2
        past_length = 27
        prediction_length = 12

        config = AutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
            distribution_output="normal",
        )
        model = AutoformerForPrediction(config)

        past_values = mindspore.Tensor(np.random.randn(batch_size, past_length, 1).astype(np.float32))
        past_time_features = mindspore.Tensor(np.random.randn(batch_size, past_length, 4).astype(np.float32))
        past_observed_mask = mindspore.Tensor(np.ones((batch_size, past_length, 1)).astype(np.float32))
        future_values = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 1).astype(np.float32))
        future_time_features = mindspore.Tensor(np.random.randn(batch_size, prediction_length, 4).astype(np.float32))

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
            future_values=future_values,
            future_time_features=future_time_features,
        )

        assert isinstance(output, Seq2SeqTSPredictionOutput)
        assert output.loss is not None
        assert output.params is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "mindspore"])
