# Copyright 2025 Autoformer PyTorch modeling and config tests
import sys
import os
import math
import pytest
import torch

# Add decoupling_code to path (use abspath to avoid issues)
decoupling_code_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "decoupling_code"))
if decoupling_code_path not in sys.path:
    sys.path.insert(0, decoupling_code_path)

# Import directly from the modules (not through __init__)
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


@pytest.mark.pytorch
class TestAutoformerConfig:
    """Tests for AutoformerConfig"""

    def test_default_config(self):
        """Test default configuration values"""
        config = AutoformerConfig(prediction_length=24)
        assert config.prediction_length == 24
        assert config.context_length == 24  # defaults to prediction_length
        assert config.d_model == 64
        assert config.encoder_layers == 2
        assert config.decoder_layers == 2
        assert config.encoder_attention_heads == 2
        assert config.decoder_attention_heads == 2
        assert config.encoder_ffn_dim == 32
        assert config.decoder_ffn_dim == 32
        assert config.distribution_output == "student_t"
        assert config.loss == "nll"
        assert config.input_size == 1
        assert config.lags_sequence == [1, 2, 3, 4, 5, 6, 7]
        assert config.scaling is True
        assert config.dropout == 0.1
        assert config.activation_function == "gelu"
        assert config.num_parallel_samples == 100
        assert config.init_std == 0.02
        assert config.label_length == 10
        assert config.moving_average == 25
        assert config.autocorrelation_factor == 3

    def test_custom_config(self):
        """Test custom configuration values"""
        config = AutoformerConfig(
            prediction_length=48,
            context_length=96,
            d_model=128,
            encoder_layers=4,
            decoder_layers=4,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            distribution_output="normal",
        )
        assert config.prediction_length == 48
        assert config.context_length == 96
        assert config.d_model == 128
        assert config.encoder_layers == 4
        assert config.decoder_layers == 4
        assert config.encoder_attention_heads == 4
        assert config.distribution_output == "normal"

    def test_config_to_dict(self):
        """Test config to dict conversion"""
        config = AutoformerConfig(prediction_length=24)
        config_dict = config.to_dict()
        assert "prediction_length" in config_dict
        assert "d_model" in config_dict
        assert config_dict["prediction_length"] == 24

    def test_config_cardinality_and_embedding(self):
        """Test config with categorical features"""
        config = AutoformerConfig(
            prediction_length=24,
            num_static_categorical_features=2,
            cardinality=[10, 20],
            embedding_dimension=[5, 10],
        )
        assert config.num_static_categorical_features == 2
        assert config.cardinality == [10, 20]
        assert config.embedding_dimension == [5, 10]

    def test_feature_size_calculation(self):
        """Test feature size calculation"""
        config = AutoformerConfig(
            prediction_length=24,
            input_size=1,
            num_time_features=4,
            num_static_real_features=0,
            num_static_categorical_features=0,
            num_dynamic_real_features=0,
        )
        # feature_size = input_size * len(lags_sequence) + num_time_features + input_size * 2
        expected_feature_size = 1 * 7 + 4 + 1 * 2  # 7 lags, 4 time features, 2 for loc/scale
        assert config.feature_size == expected_feature_size


@pytest.mark.pytorch
class TestAutoformerSeriesDecomposition:
    """Tests for AutoformerSeriesDecompositionLayer"""

    def test_decomposition_forward(self):
        """Test series decomposition forward pass"""
        batch_size = 2
        seq_len = 20
        hidden_size = 64

        config = AutoformerConfig(prediction_length=12, d_model=hidden_size, moving_average=5)
        decomp = AutoformerSeriesDecompositionLayer(config)
        x = torch.randn(batch_size, seq_len, hidden_size)

        seasonal, trend = decomp(x)

        assert seasonal.shape == (batch_size, seq_len, hidden_size)
        assert trend.shape == (batch_size, seq_len, hidden_size)
        assert not torch.isnan(seasonal).any()
        assert not torch.isnan(trend).any()
        # seasonal + trend should approximately equal input
        reconstructed = seasonal + trend
        assert torch.allclose(reconstructed, x, atol=1e-5)


@pytest.mark.pytorch
class TestAutoformerValueEmbedding:
    """Tests for AutoformerValueEmbedding"""

    def test_value_embedding_forward(self):
        """Test value embedding forward pass"""
        batch_size = 2
        seq_len = 10
        feature_size = 16
        d_model = 64

        embedding = AutoformerValueEmbedding(feature_size=feature_size, d_model=d_model)
        x = torch.randn(batch_size, seq_len, feature_size)

        output = embedding(x)

        assert output.shape == (batch_size, seq_len, d_model)
        assert not torch.isnan(output).any()


@pytest.mark.pytorch
class TestAutoformerSinusoidalPositionalEmbedding:
    """Tests for AutoformerSinusoidalPositionalEmbedding"""

    def test_positional_embedding_forward(self):
        """Test positional embedding forward pass"""
        num_positions = 100
        embedding_dim = 64

        pos_emb = AutoformerSinusoidalPositionalEmbedding(num_positions, embedding_dim)
        input_shape = torch.Size([2, 20])  # batch_size=2, seq_len=20

        output = pos_emb(input_shape)

        assert output.shape == (2, 20, embedding_dim)
        assert not torch.isnan(output).any()

    def test_positional_embedding_with_past_key_values(self):
        """Test positional embedding with past key values"""
        num_positions = 100
        embedding_dim = 64

        pos_emb = AutoformerSinusoidalPositionalEmbedding(num_positions, embedding_dim)
        input_shape = torch.Size([2, 10])
        past_key_values_length = 5

        output = pos_emb(input_shape, past_key_values_length=past_key_values_length)

        assert output.shape == (2, 10, embedding_dim)


@pytest.mark.pytorch
class TestAutoformerFeatureEmbedder:
    """Tests for AutoformerFeatureEmbedder"""

    def test_feature_embedder_forward(self):
        """Test feature embedder forward pass"""
        batch_size = 2
        num_features = 3
        cardinalities = [10, 20, 5]
        embedding_dims = [8, 16, 4]

        embedder = AutoformerFeatureEmbedder(cardinalities=cardinalities, embedding_dims=embedding_dims)
        features = torch.randint(0, 5, (batch_size, num_features))

        output = embedder(features)

        expected_dim = sum(embedding_dims)
        assert output.shape == (batch_size, expected_dim)
        assert not torch.isnan(output).any()

    def test_feature_embedder_single_feature(self):
        """Test feature embedder with single feature"""
        batch_size = 2
        cardinalities = [10]
        embedding_dims = [8]

        embedder = AutoformerFeatureEmbedder(cardinalities=cardinalities, embedding_dims=embedding_dims)
        features = torch.randint(0, 10, (batch_size, 1))

        output = embedder(features)

        assert output.shape == (batch_size, 8)


@pytest.mark.pytorch
class TestAutoformerScaler:
    """Tests for Autoformer scalers"""

    def test_std_scaler_forward(self):
        """Test std scaler forward pass"""
        batch_size = 2
        seq_len = 10
        num_channels = 1

        config = AutoformerConfig(prediction_length=12)
        scaler = AutoformerStdScaler(config)
        data = torch.randn(batch_size, seq_len, num_channels)
        observed_indicator = torch.ones_like(data, dtype=torch.bool)

        scaled_data, loc, scale = scaler(data, observed_indicator)

        assert scaled_data.shape == (batch_size, seq_len, num_channels)
        assert loc.shape[0] == batch_size
        assert scale.shape[0] == batch_size
        assert not torch.isnan(scaled_data).any()

    def test_mean_scaler_forward(self):
        """Test mean scaler forward pass"""
        batch_size = 2
        seq_len = 10
        num_channels = 1

        config = AutoformerConfig(prediction_length=12)
        scaler = AutoformerMeanScaler(config)
        data = torch.randn(batch_size, seq_len, num_channels)
        observed_indicator = torch.ones_like(data, dtype=torch.bool)

        scaled_data, loc, scale = scaler(data, observed_indicator)

        assert scaled_data.shape == (batch_size, seq_len, num_channels)
        assert loc.shape[0] == batch_size
        assert scale.shape[0] == batch_size
        assert not torch.isnan(scaled_data).any()

    def test_nop_scaler_forward(self):
        """Test nop scaler forward pass"""
        batch_size = 2
        seq_len = 10
        num_channels = 1

        config = AutoformerConfig(prediction_length=12)
        scaler = AutoformerNOPScaler(config)
        data = torch.randn(batch_size, seq_len, num_channels)

        scaled_data, loc, scale = scaler(data)

        assert scaled_data.shape == (batch_size, seq_len, num_channels)
        # NOP scaler should return data unchanged
        assert torch.allclose(scaled_data, data, atol=1e-6)


@pytest.mark.pytorch
class TestAutoformerAttention:
    """Tests for AutoformerAttention"""

    def test_attention_forward(self):
        """Test attention forward pass"""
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
        hidden_states = torch.randn(batch_size, seq_len, embed_dim)

        output, attn_weights = attention(hidden_states)

        assert output.shape == (batch_size, seq_len, embed_dim)
        assert not torch.isnan(output).any()

    def test_attention_cross_attention(self):
        """Test attention with cross attention"""
        batch_size = 2
        tgt_len = 10
        src_len = 15
        embed_dim = 64
        num_heads = 4

        attention = AutoformerAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=0.1,
            is_decoder=True,
            autocorrelation_factor=3,
        )
        hidden_states = torch.randn(batch_size, tgt_len, embed_dim)
        encoder_hidden_states = torch.randn(batch_size, src_len, embed_dim)

        output, attn_weights = attention(
            hidden_states=hidden_states,
            key_value_states=encoder_hidden_states,
        )

        assert output.shape == (batch_size, tgt_len, embed_dim)
        assert not torch.isnan(output).any()


@pytest.mark.pytorch
class TestAutoformerEncoderLayer:
    """Tests for AutoformerEncoderLayer"""

    def test_encoder_layer_forward(self):
        """Test encoder layer forward pass"""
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
        hidden_states = torch.randn(batch_size, seq_len, d_model)
        attention_mask = None

        output, = encoder_layer(hidden_states, attention_mask)

        assert output.shape == (batch_size, seq_len, d_model)
        assert not torch.isnan(output).any()


@pytest.mark.pytorch
class TestAutoformerDecoderLayer:
    """Tests for AutoformerDecoderLayer"""

    def test_decoder_layer_forward(self):
        """Test decoder layer forward pass"""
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
        hidden_states = torch.randn(batch_size, seq_len, d_model)

        output, = decoder_layer(hidden_states)

        assert output[0].shape == (batch_size, seq_len, d_model)  # hidden_states
        assert output[1].shape == (batch_size, seq_len, config.feature_size)  # trend
        assert not torch.isnan(output[0]).any()
        assert not torch.isnan(output[1]).any()


@pytest.mark.pytorch
class TestAutoformerEncoder:
    """Tests for AutoformerEncoder"""

    def test_encoder_forward(self):
        """Test encoder forward pass"""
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
        inputs_embeds = torch.randn(batch_size, seq_len, feature_size)

        output = encoder(inputs_embeds=inputs_embeds)

        assert isinstance(output, BaseModelOutput)
        assert output.last_hidden_state.shape == (batch_size, seq_len, d_model)
        assert not torch.isnan(output.last_hidden_state).any()


@pytest.mark.pytorch
class TestAutoformerDecoder:
    """Tests for AutoformerDecoder"""

    def test_decoder_forward(self):
        """Test decoder forward pass"""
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
        inputs_embeds = torch.randn(batch_size, seq_len, feature_size)
        trend = torch.randn(batch_size, seq_len, feature_size)

        output = decoder(inputs_embeds=inputs_embeds, trend=trend)

        assert isinstance(output, AutoFormerDecoderOutput)
        assert output.last_hidden_state.shape == (batch_size, seq_len, feature_size)
        assert output.trend.shape == (batch_size, seq_len, feature_size)
        assert not torch.isnan(output.last_hidden_state).any()


@pytest.mark.pytorch
class TestAutoformerModel:
    """Tests for AutoformerModel"""

    def test_model_forward(self):
        """Test model forward pass"""
        batch_size = 2
        past_length = 27  # context_length (20) + max(lags_sequence) (7)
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

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
        future_values = torch.randn(batch_size, prediction_length, 1)
        future_time_features = torch.randn(batch_size, prediction_length, 4)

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
        assert not torch.isnan(output.last_hidden_state).any()

    def test_model_forward_without_future(self):
        """Test model forward pass without future values (inference mode)"""
        batch_size = 2
        past_length = 27

        config = AutoformerConfig(
            prediction_length=12,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        model = AutoformerModel(config)

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
        )

        # Without future values, decoder outputs should be empty
        assert isinstance(output, AutoformerModelOutput)

    def test_model_get_lagged_subsequences(self):
        """Test get_lagged_subsequences method"""
        batch_size = 2
        seq_len = 30

        config = AutoformerConfig(
            prediction_length=12,
            context_length=20,
            lags_sequence=[1, 2, 3],
        )
        model = AutoformerModel(config)

        sequence = torch.randn(batch_size, seq_len, 1)
        subsequences_length = 20

        lagged = model.get_lagged_subsequences(sequence, subsequences_length)

        # Should have shape (batch, subseq_len, feature_size, num_lags)
        assert lagged.shape[0] == batch_size
        assert lagged.shape[1] == subsequences_length
        assert lagged.shape[3] == len(config.lags_sequence)

    def test_model_output_attentions(self):
        """Test model with output_attentions=True"""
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

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
        future_values = torch.randn(batch_size, prediction_length, 1)
        future_time_features = torch.randn(batch_size, prediction_length, 4)

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
            future_values=future_values,
            future_time_features=future_time_features,
            output_attentions=True,
        )

        assert output.encoder_attentions is not None
        assert output.decoder_attentions is not None

    def test_model_output_hidden_states(self):
        """Test model with output_hidden_states=True"""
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

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
        future_values = torch.randn(batch_size, prediction_length, 1)
        future_time_features = torch.randn(batch_size, prediction_length, 4)

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
            future_values=future_values,
            future_time_features=future_time_features,
            output_hidden_states=True,
        )

        assert output.encoder_hidden_states is not None
        assert output.decoder_hidden_states is not None


@pytest.mark.pytorch
class TestAutoformerForPrediction:
    """Tests for AutoformerForPrediction"""

    def test_prediction_forward_with_labels(self):
        """Test prediction forward pass with labels (training mode)"""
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

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
        future_values = torch.randn(batch_size, prediction_length, 1)
        future_time_features = torch.randn(batch_size, prediction_length, 4)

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
        assert not torch.isnan(output.loss)
        assert output.loss.item() > 0

    def test_prediction_forward_without_labels(self):
        """Test prediction forward pass without labels (inference mode)"""
        batch_size = 2
        past_length = 27

        config = AutoformerConfig(
            prediction_length=12,
            context_length=20,
            input_size=1,
            num_time_features=4,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        model = AutoformerForPrediction(config)

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
        )

        assert isinstance(output, Seq2SeqTSPredictionOutput)
        # Without future values, loss should be None
        assert output.loss is None

    def test_prediction_with_static_features(self):
        """Test prediction with static categorical and real features"""
        batch_size = 2
        past_length = 27
        prediction_length = 12

        config = AutoformerConfig(
            prediction_length=prediction_length,
            context_length=20,
            input_size=1,
            num_time_features=4,
            num_static_categorical_features=2,
            cardinality=[5, 10],
            embedding_dimension=[4, 8],
            num_static_real_features=2,
            d_model=64,
            encoder_layers=2,
            decoder_layers=2,
        )
        model = AutoformerForPrediction(config)

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
        future_values = torch.randn(batch_size, prediction_length, 1)
        future_time_features = torch.randn(batch_size, prediction_length, 4)
        static_categorical_features = torch.randint(0, 5, (batch_size, 2))
        static_real_features = torch.randn(batch_size, 2)

        output = model(
            past_values=past_values,
            past_time_features=past_time_features,
            past_observed_mask=past_observed_mask,
            future_values=future_values,
            future_time_features=future_time_features,
            static_categorical_features=static_categorical_features,
            static_real_features=static_real_features,
        )

        assert isinstance(output, Seq2SeqTSPredictionOutput)
        assert output.loss is not None
        assert not torch.isnan(output.loss)

    def test_prediction_different_distributions(self):
        """Test prediction with different distribution outputs"""
        batch_size = 2
        past_length = 27
        prediction_length = 12

        for dist_output in ["student_t", "normal"]:
            config = AutoformerConfig(
                prediction_length=prediction_length,
                context_length=20,
                input_size=1,
                num_time_features=4,
                d_model=64,
                encoder_layers=2,
                decoder_layers=2,
                distribution_output=dist_output,
            )
            model = AutoformerForPrediction(config)

            past_values = torch.randn(batch_size, past_length, 1)
            past_time_features = torch.randn(batch_size, past_length, 4)
            past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
            future_values = torch.randn(batch_size, prediction_length, 1)
            future_time_features = torch.randn(batch_size, prediction_length, 4)

            output = model(
                past_values=past_values,
                past_time_features=past_time_features,
                past_observed_mask=past_observed_mask,
                future_values=future_values,
                future_time_features=future_time_features,
            )

            assert isinstance(output, Seq2SeqTSPredictionOutput)
            assert output.loss is not None
            assert not torch.isnan(output.loss)

    def test_generate_method(self):
        """Test generate method for sampling"""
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
            num_parallel_samples=10,
        )
        model = AutoformerForPrediction(config)

        past_values = torch.randn(batch_size, past_length, 1)
        past_time_features = torch.randn(batch_size, past_length, 4)
        past_observed_mask = torch.ones_like(past_values, dtype=torch.bool)
        future_time_features = torch.randn(batch_size, prediction_length, 4)

        output = model.generate(
            past_values=past_values,
            past_time_features=past_time_features,
            future_time_features=future_time_features,
            past_observed_mask=past_observed_mask,
        )

        assert output.sequences is not None
        expected_shape = (batch_size, config.num_parallel_samples, prediction_length)
        assert output.sequences.shape == expected_shape
        assert not torch.isnan(output.sequences).any()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "pytorch"])
