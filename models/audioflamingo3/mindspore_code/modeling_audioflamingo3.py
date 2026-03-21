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

import math
from typing import Optional, Tuple, Any

import mindspore
from mindspore import nn, mint, ops, Tensor
from mindspore import ops as ms_ops

from .utils import (
    PreTrainedModel,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    ACT2FN,
    create_bidirectional_mask,
    eager_attention_forward,
    ALL_ATTENTION_FUNCTIONS,
    logging,
    auto_docstring,
    merge_with_config_defaults,
    capture_outputs,
)
from .configuration_audioflamingo3 import AudioFlamingo3Config, AudioFlamingo3EncoderConfig


logger = logging.get_logger(__name__)


class AudioFlamingo3Attention(nn.Cell):
    """Multi-headed attention from 'Attention Is All You Need' paper."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        is_decoder: bool = False,
        bias: bool = True,
        is_causal: bool = False,
        layer_idx: Optional[int] = None,
        config: Optional[AudioFlamingo3Config] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.config = config

        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {num_heads})."
            )
        self.scaling = self.head_dim ** -0.5
        self.is_decoder = is_decoder
        self.is_causal = is_causal
        self.layer_idx = layer_idx

        self.k_proj = mint.nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = mint.nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = mint.nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = mint.nn.Linear(embed_dim, embed_dim, bias=bias)

    def construct(
        self,
        hidden_states: Tensor,
        key_value_states: Optional[Tensor] = None,
        past_key_values: Optional[Tuple] = None,
        attention_mask: Optional[Tensor] = None,
        output_attentions: bool = False,
        cache_position: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """Input shape: Batch x Time x Channel"""

        # If key_value_states are provided this layer is used as a cross-attention layer
        is_cross_attention = key_value_states is not None

        # Determine input shapes
        bsz, tgt_len = hidden_states.shape[:-1]

        # Apply scaling in q_proj output
        query_states = self.q_proj(hidden_states) * self.scaling
        query_states = query_states.view(bsz, tgt_len, self.num_heads, self.head_dim)
        query_states = ms_ops.transpose(query_states, (0, 2, 1, 3))

        # Use key_value_states if cross attention
        current_states = key_value_states if key_value_states is not None else hidden_states

        key_states = self.k_proj(current_states).view(bsz, -1, self.num_heads, self.head_dim)
        value_states = self.v_proj(current_states).view(bsz, -1, self.num_heads, self.head_dim)
        key_states = ms_ops.transpose(key_states, (0, 2, 1, 3))
        value_states = ms_ops.transpose(value_states, (0, 2, 1, 3))

        # Get attention function
        attn_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            getattr(self.config, '_attn_implementation', 'eager') if self.config else 'eager',
            eager_attention_forward
        )

        attn_output, attn_weights = attn_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.dropout,
            scaling=1.0,
            output_attentions=output_attentions,
            **kwargs,
        )

        attn_output = ms_ops.transpose(attn_output, (0, 2, 1, 3))
        attn_output = attn_output.view(bsz, tgt_len, -1)
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights


class AudioFlamingo3EncoderLayer(GradientCheckpointingLayer):
    """Encoder layer with self-attention and feed-forward network."""

    def __init__(self, config: AudioFlamingo3EncoderConfig):
        super().__init__()
        self.embed_dim = config.hidden_size

        self.self_attn = AudioFlamingo3Attention(
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout,
            config=config,
        )
        self.self_attn_layer_norm = mint.nn.LayerNorm((self.embed_dim,))
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = mint.nn.Linear(self.embed_dim, config.intermediate_size)
        self.fc2 = mint.nn.Linear(config.intermediate_size, self.embed_dim)
        self.final_layer_norm = mint.nn.LayerNorm((self.embed_dim,))

    def construct(
        self,
        hidden_states: Tensor,
        attention_mask: Tensor,
        output_attentions: bool = False,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        """
        Args:
            hidden_states: input to the layer of shape `(batch, seq_len, embed_dim)`
            attention_mask: attention mask of size `(batch, 1, tgt_len, src_len)`
            output_attentions: Whether or not to return the attentions tensors
        """
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        if self.training and self.dropout > 0:
            hidden_states = ms_ops.dropout(hidden_states, p=self.dropout)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        if self.training and self.activation_dropout > 0:
            hidden_states = ms_ops.dropout(hidden_states, p=self.activation_dropout)
        hidden_states = self.fc2(hidden_states)
        if self.training and self.dropout > 0:
            hidden_states = ms_ops.dropout(hidden_states, p=self.dropout)
        hidden_states = residual + hidden_states

        # Clamp for fp16 stability
        if hidden_states.dtype == mindspore.float16:
            clamp_value = 65500.0  # Approximate max for fp16 minus some margin
            hidden_states = mint.clamp(hidden_states, min=-clamp_value, max=clamp_value)

        return hidden_states, attn_weights


class AudioFlamingo3PreTrainedModel(PreTrainedModel):
    """Base class for all AudioFlamingo3 models."""
    config_class = AudioFlamingo3Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True


class AudioFlamingo3Encoder(AudioFlamingo3PreTrainedModel):
    """
    AudioFlamingo3 encoder: Whisper-style encoder with Conv1d feature extraction,
    transformer layers, and average pooling.
    """

    config_class = AudioFlamingo3EncoderConfig
    main_input_name = "input_features"

    def __init__(self, config: AudioFlamingo3EncoderConfig):
        super().__init__(config)
        self.dropout = config.dropout
        self.layerdrop = config.layerdrop

        embed_dim = config.hidden_size
        self.num_mel_bins = config.num_mel_bins
        self.max_source_positions = config.max_source_positions
        self.embed_scale = math.sqrt(embed_dim) if config.scale_embedding else 1.0

        # Conv front-end for feature extraction
        self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1, pad_mode="pad", has_bias=True)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1, pad_mode="pad", has_bias=True)

        # Positional embeddings
        self.embed_positions = mint.nn.Embedding(self.max_source_positions, embed_dim)

        # Transformer layers
        self.layers = nn.CellList([AudioFlamingo3EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.layer_norm = mint.nn.LayerNorm((embed_dim,))

        # Average pooling after transformer
        self.avg_pooler = nn.AvgPool1d(2, stride=2)

        # Initialize weights
        self.post_init()

    def _freeze_parameters(self):
        """Freeze all parameters."""
        for param in self.get_parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Cell:
        return self.conv1

    def set_input_embeddings(self, value: nn.Cell):
        self.conv1 = value

    @merge_with_config_defaults
    @capture_outputs
    def construct(
        self,
        input_features: Tensor,
        input_features_mask: Optional[Tensor] = None,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        r"""
        Args:
            input_features: shape `(batch_size, feature_size, sequence_length)`
                Log-Mel features extracted from raw audio.
            input_features_mask: shape `(batch_size, sequence_length)`, *optional*
                Mask to avoid performing attention on padding feature indices.
                Mask values selected in `[0, 1]`: 1 for tokens that are **not masked**,
                0 for tokens that are **masked**.
        """
        batch_size = input_features.shape[0]

        # Calculate sequence length after conv2 downsampling
        seq_len = (input_features.shape[-1] - 1) // 2 + 1

        # Handle input_features_mask
        if input_features_mask is None:
            input_features_mask = mint.ones((batch_size, seq_len), dtype=mindspore.int32)
        else:
            # Compute actual lengths after downsampling
            input_features_lengths = input_features_mask.sum(-1)
            input_features_lengths = (input_features_lengths - 1) // 2 + 1
            indices = mint.arange(seq_len, dtype=mindspore.int32)
            input_features_mask = indices[None, :] < input_features_lengths[:, None]
            input_features_mask = input_features_mask.astype(mindspore.int32)

        # Conv front-end: (batch, num_mel_bins, seq_len) -> (batch, hidden_size, seq_len/2)
        inputs_embeds = ms_ops.gelu(self.conv1(input_features))
        inputs_embeds = ms_ops.gelu(self.conv2(inputs_embeds))
        inputs_embeds = ms_ops.transpose(inputs_embeds, (0, 2, 1))  # (batch, seq_len/2, hidden_size)

        # Add positional embeddings
        positions = mint.arange(inputs_embeds.shape[1], dtype=mindspore.int32)
        hidden_states = inputs_embeds + self.embed_positions(positions)
        if self.training and self.dropout > 0:
            hidden_states = ms_ops.dropout(hidden_states, p=self.dropout)

        # Create bidirectional attention mask
        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=input_features_mask,
        )

        # Transformer stack with LayerDrop (simplified - no stochastic depth in MindSpore eval mode)
        for layer in self.layers:
            hidden_states, _ = layer(hidden_states, attention_mask)

        # Average pooling (time/2) + LayerNorm
        hidden_states = ms_ops.transpose(hidden_states, (0, 2, 1))  # (batch, hidden_size, seq_len)
        hidden_states = self.avg_pooler(hidden_states)  # (batch, hidden_size, seq_len/2)
        hidden_states = ms_ops.transpose(hidden_states, (0, 2, 1))  # (batch, seq_len/2, hidden_size)
        hidden_states = self.layer_norm(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=None,
        )

    def _get_feat_extract_output_lengths(self, input_lengths: Tensor):
        """
        Computes the output length of the convolutional layers.
        """
        input_lengths = (input_lengths - 1) // 2 + 1
        output_lengths = (input_lengths - 2) // 2 + 1
        return input_lengths, output_lengths


class AudioFlamingo3MultiModalProjector(nn.Cell):
    """
    Audio adaptor (small MLP) that projects AudioFlamingo3Encoder features
    to the LLM embedding space so they can replace `<sound>` tokens.
    """

    def __init__(self, config: AudioFlamingo3Config):
        super().__init__()
        audio_hidden_size = config.audio_config.hidden_size
        text_hidden_size = config.text_config.get("hidden_size", 4096) if isinstance(config.text_config, dict) else getattr(config.text_config, "hidden_size", 4096)

        self.linear_1 = mint.nn.Linear(
            audio_hidden_size, text_hidden_size, bias=config.projector_bias
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = mint.nn.Linear(
            text_hidden_size, text_hidden_size, bias=config.projector_bias
        )

    def construct(self, audio_features):
        hidden_states = self.linear_1(audio_features)
        hidden_states = self.act(hidden_states)
        hidden_states = self.linear_2(hidden_states)
        return hidden_states


__all__ = [
    "AudioFlamingo3Encoder",
    "AudioFlamingo3PreTrainedModel",
    "AudioFlamingo3MultiModalProjector",
    "AudioFlamingo3Attention",
    "AudioFlamingo3EncoderLayer",
]
