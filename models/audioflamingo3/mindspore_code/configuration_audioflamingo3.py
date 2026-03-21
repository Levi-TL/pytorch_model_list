# Copyright 2025 NVIDIA CORPORATION and the HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from .utils import PreTrainedConfig, logging


logger = logging.get_logger(__name__)


class AudioFlamingo3EncoderConfig(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of an [`AudioFlamingo3Encoder`].

    Args:
        num_mel_bins (`int`, *optional*, defaults to 128):
            Number of mel features used per input features.
        num_hidden_layers (`int`, *optional*, defaults to 32):
            Number of encoder layers.
        num_attention_heads (`int`, *optional*, defaults to 20):
            Number of attention heads for each attention layer.
        intermediate_size (`int`, *optional*, defaults to 5120):
            Dimensionality of the intermediate layer in encoder.
        layerdrop (`float`, *optional*, defaults to 0.0):
            The LayerDrop probability for the encoder.
        activation_function (`str`, *optional*, defaults to `"gelu"`):
            The non-linear activation function.
        hidden_size (`int`, *optional*, defaults to 1280):
            Dimensionality of the layers.
        dropout (`float`, *optional*, defaults to 0.0):
            The dropout probability.
        attention_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for the attention probabilities.
        activation_dropout (`float`, *optional*, defaults to 0.0):
            The dropout ratio for activations.
        initializer_range (`float`, *optional*, defaults to 0.02):
            The standard deviation for initializing weight matrices.
        scale_embedding (`bool`, *optional*, defaults to `False`):
            Scale embeddings by dividing by sqrt(hidden_size).
        max_source_positions (`int`, *optional*, defaults to 1500):
            The maximum sequence length.
    """

    model_type = "audioflamingo3_encoder"

    attribute_map = {
        "d_model": "hidden_size",
        "encoder_layers": "num_hidden_layers",
        "encoder_attention_heads": "num_attention_heads",
        "encoder_ffn_dim": "intermediate_size",
        "encoder_layerdrop": "layerdrop",
    }

    def __init__(
        self,
        num_mel_bins=128,
        num_hidden_layers=32,
        num_attention_heads=20,
        intermediate_size=5120,
        layerdrop=0.0,
        activation_function="gelu",
        hidden_size=1280,
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
        initializer_range=0.02,
        scale_embedding=False,
        max_source_positions=1500,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.num_mel_bins = num_mel_bins
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.dropout = dropout
        self.attention_dropout = attention_dropout
        self.activation_dropout = activation_dropout
        self.activation_function = activation_function
        self.initializer_range = initializer_range
        self.layerdrop = layerdrop
        self.scale_embedding = scale_embedding
        self.max_source_positions = max_source_positions


class AudioFlamingo3Config(PreTrainedConfig):
    r"""
    This is the configuration class to store the configuration of an [`AudioFlamingo3ForConditionalGeneration`].

    Args:
        audio_config (`Union[AudioFlamingo3EncoderConfig, dict]`, *optional*):
            The config object or dictionary of the audio backbone.
        text_config (`dict`, *optional*):
            The config object or dictionary of the text backbone.
        audio_token_id (`int`, *optional*, defaults to 151669):
            The audio token index.
        projector_hidden_act (`str`, *optional*, defaults to `"gelu"`):
            Activation function used in the projector.
        projector_bias (`bool`, *optional*, defaults to `True`):
            Whether to include bias terms in the projector.
    """

    model_type = "audioflamingo3"

    def __init__(
        self,
        audio_config=None,
        text_config=None,
        audio_token_id=151669,
        projector_hidden_act="gelu",
        projector_bias=True,
        **kwargs,
    ):
        self.audio_token_id = audio_token_id

        if isinstance(audio_config, dict):
            audio_config = AudioFlamingo3EncoderConfig(**audio_config)
        elif audio_config is None:
            audio_config = AudioFlamingo3EncoderConfig()

        self.audio_config = audio_config
        self.text_config = text_config if text_config is not None else {}
        self.projector_hidden_act = projector_hidden_act
        self.projector_bias = projector_bias

        super().__init__(**kwargs)


__all__ = ["AudioFlamingo3Config", "AudioFlamingo3EncoderConfig"]
