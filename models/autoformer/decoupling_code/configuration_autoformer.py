# Copyright 2025 Autoformer decoupled configuration
try:
    from .utils import PreTrainedConfig, logging
except ImportError:
    from utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class AutoformerConfig(PreTrainedConfig):
    """
    This is the configuration class to store the configuration of an AutoformerModel.

    Args:
        prediction_length (int):
            The prediction length for the decoder.
        context_length (int, optional, defaults to prediction_length):
            The context length for the encoder.
        distribution_output (str, optional, defaults to "student_t"):
            The distribution emission head for the model.
        loss (str, optional, defaults to "nll"):
            The loss function for the model.
        input_size (int, optional, defaults to 1):
            The size of the target variable.
        lags_sequence (list[int], optional, defaults to [1, 2, 3, 4, 5, 6, 7]):
            The lags of the input time series.
        scaling (bool, optional, defaults to True):
            Whether to scale the input targets.
        num_time_features (int, optional, defaults to 0):
            The number of time features.
        num_dynamic_real_features (int, optional, defaults to 0):
            The number of dynamic real valued features.
        num_static_categorical_features (int, optional, defaults to 0):
            The number of static categorical features.
        num_static_real_features (int, optional, defaults to 0):
            The number of static real valued features.
        cardinality (list[int], optional):
            The cardinality for each static categorical feature.
        embedding_dimension (list[int], optional):
            The dimension of the embedding for each static categorical feature.
        d_model (int, optional, defaults to 64):
            Dimensionality of the transformer layers.
        encoder_layers (int, optional, defaults to 2):
            Number of encoder layers.
        decoder_layers (int, optional, defaults to 2):
            Number of decoder layers.
        encoder_attention_heads (int, optional, defaults to 2):
            Number of attention heads for encoder.
        decoder_attention_heads (int, optional, defaults to 2):
            Number of attention heads for decoder.
        encoder_ffn_dim (int, optional, defaults to 32):
            Dimension of the intermediate layer in encoder.
        decoder_ffn_dim (int, optional, defaults to 32):
            Dimension of the intermediate layer in decoder.
        activation_function (str, optional, defaults to "gelu"):
            The non-linear activation function.
        dropout (float, optional, defaults to 0.1):
            The dropout probability.
        encoder_layerdrop (float, optional, defaults to 0.1):
            The dropout probability for encoder layers.
        decoder_layerdrop (float, optional, defaults to 0.1):
            The dropout probability for decoder layers.
        attention_dropout (float, optional, defaults to 0.1):
            The dropout probability for attention.
        activation_dropout (float, optional, defaults to 0.1):
            The dropout probability for feed-forward networks.
        num_parallel_samples (int, optional, defaults to 100):
            The number of samples to generate in parallel for inference.
        init_std (float, optional, defaults to 0.02):
            The standard deviation for weight initialization.
        use_cache (bool, optional, defaults to True):
            Whether to use past key/values for speed up decoding.
        label_length (int, optional, defaults to 10):
            Start token length of the Autoformer decoder.
        moving_average (int, optional, defaults to 25):
            The window size of the moving average.
        autocorrelation_factor (int, optional, defaults to 3):
            Attention factor for finding top k autocorrelations.
    """

    model_type = "autoformer"
    attribute_map = {
        "hidden_size": "d_model",
        "num_attention_heads": "encoder_attention_heads",
        "num_hidden_layers": "encoder_layers",
    }

    def __init__(
        self,
        prediction_length: int = None,
        context_length: int = None,
        distribution_output: str = "student_t",
        loss: str = "nll",
        input_size: int = 1,
        lags_sequence: list = None,
        scaling: bool = True,
        num_time_features: int = 0,
        num_dynamic_real_features: int = 0,
        num_static_categorical_features: int = 0,
        num_static_real_features: int = 0,
        cardinality: list = None,
        embedding_dimension: list = None,
        d_model: int = 64,
        encoder_attention_heads: int = 2,
        decoder_attention_heads: int = 2,
        encoder_layers: int = 2,
        decoder_layers: int = 2,
        encoder_ffn_dim: int = 32,
        decoder_ffn_dim: int = 32,
        activation_function: str = "gelu",
        dropout: float = 0.1,
        encoder_layerdrop: float = 0.1,
        decoder_layerdrop: float = 0.1,
        attention_dropout: float = 0.1,
        activation_dropout: float = 0.1,
        num_parallel_samples: int = 100,
        init_std: float = 0.02,
        use_cache: bool = True,
        is_encoder_decoder: bool = True,
        label_length: int = 10,
        moving_average: int = 25,
        autocorrelation_factor: int = 3,
        **kwargs,
    ):
        # Default lags_sequence
        if lags_sequence is None:
            lags_sequence = [1, 2, 3, 4, 5, 6, 7]

        # Time series specific configuration
        self.prediction_length = prediction_length
        self.context_length = context_length if context_length is not None else prediction_length
        self.distribution_output = distribution_output
        self.loss = loss
        self.input_size = input_size
        self.num_time_features = num_time_features
        self.lags_sequence = lags_sequence
        self.scaling = scaling
        self.num_dynamic_real_features = num_dynamic_real_features
        self.num_static_real_features = num_static_real_features
        self.num_static_categorical_features = num_static_categorical_features

        if cardinality is not None and num_static_categorical_features > 0:
            if len(cardinality) != num_static_categorical_features:
                raise ValueError(
                    "The cardinality should be a list of the same length as `num_static_categorical_features`"
                )
            self.cardinality = cardinality
        else:
            self.cardinality = [0]

        if embedding_dimension is not None and num_static_categorical_features > 0:
            if len(embedding_dimension) != num_static_categorical_features:
                raise ValueError(
                    "The embedding dimension should be a list of the same length as `num_static_categorical_features`"
                )
            self.embedding_dimension = embedding_dimension
        else:
            self.embedding_dimension = [min(50, (cat + 1) // 2) for cat in self.cardinality]

        self.num_parallel_samples = num_parallel_samples

        # Transformer architecture configuration
        self.feature_size = input_size * len(self.lags_sequence) + self._number_of_features
        self.d_model = d_model
        self.encoder_attention_heads = encoder_attention_heads
        self.decoder_attention_heads = decoder_attention_heads
        self.encoder_ffn_dim = encoder_ffn_dim
        self.decoder_ffn_dim = decoder_ffn_dim
        self.encoder_layers = encoder_layers
        self.decoder_layers = decoder_layers

        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.encoder_layerdrop = encoder_layerdrop
        self.decoder_layerdrop = decoder_layerdrop

        self.activation_function = activation_function
        self.init_std = init_std

        self.use_cache = use_cache

        # Autoformer specific
        self.label_length = label_length
        self.moving_average = moving_average
        self.autocorrelation_factor = autocorrelation_factor

        super().__init__(is_encoder_decoder=is_encoder_decoder, **kwargs)

    @property
    def _number_of_features(self) -> int:
        return (
            sum(self.embedding_dimension)
            + self.num_dynamic_real_features
            + self.num_time_features
            + self.num_static_real_features
            + self.input_size * 2  # log1p(abs(loc)) and log(scale)
        )


__all__ = ["AutoformerConfig"]
