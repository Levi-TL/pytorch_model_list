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
from typing import Optional, Tuple, Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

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


class AudioFlamingo3Attention(nn.Module):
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

        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple] = None,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        cache_position: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Input shape: Batch x Time x Channel"""

        # If key_value_states are provided this layer is used as a cross-attention layer
        is_cross_attention = key_value_states is not None

        # Determine input shapes
        bsz, tgt_len = hidden_states.shape[:-1]
        q_input_shape = (bsz, tgt_len, self.num_heads, self.head_dim)

        # Apply scaling in q_proj output
        query_states = self.q_proj(hidden_states) * self.scaling
        query_states = query_states.view(*q_input_shape)
        query_states = query_states.transpose(1, 2).contiguous()

        # Use key_value_states if cross attention
        current_states = key_value_states if key_value_states is not None else hidden_states

        key_states = self.k_proj(current_states).view(bsz, -1, self.num_heads, self.head_dim)
        value_states = self.v_proj(current_states).view(bsz, -1, self.num_heads, self.head_dim)
        key_states = key_states.transpose(1, 2).contiguous()
        value_states = value_states.transpose(1, 2).contiguous()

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

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, tgt_len, -1)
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
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.dropout = config.dropout
        self.activation_fn = ACT2FN[config.activation_function]
        self.activation_dropout = config.activation_dropout
        self.fc1 = nn.Linear(self.embed_dim, config.intermediate_size)
        self.fc2 = nn.Linear(config.intermediate_size, self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        output_attentions: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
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
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.activation_fn(self.fc1(hidden_states))
        hidden_states = F.dropout(hidden_states, p=self.activation_dropout, training=self.training)
        hidden_states = self.fc2(hidden_states)
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)
        hidden_states = residual + hidden_states

        # Clamp for fp16 stability
        if hidden_states.dtype == torch.float16:
            clamp_value = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_value, max=clamp_value)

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
        self.conv1 = nn.Conv1d(self.num_mel_bins, embed_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, stride=2, padding=1)

        # Positional embeddings
        self.embed_positions = nn.Embedding(self.max_source_positions, embed_dim)
        self.embed_positions.requires_grad_(False)

        # Transformer layers
        self.layers = nn.ModuleList([AudioFlamingo3EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.layer_norm = nn.LayerNorm(embed_dim)

        # Average pooling after transformer
        self.avg_pooler = nn.AvgPool1d(2, stride=2)

        self.gradient_checkpointing = False
        # Initialize weights
        self.post_init()

    def _freeze_parameters(self):
        """Freeze all parameters."""
        for param in self.parameters():
            param.requires_grad = False
        self._requires_grad = False

    def get_input_embeddings(self) -> nn.Module:
        return self.conv1

    def set_input_embeddings(self, value: nn.Module):
        self.conv1 = value

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_features: torch.Tensor,
        input_features_mask: Optional[torch.Tensor] = None,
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
            input_features_mask = torch.ones(batch_size, seq_len, device=input_features.device, dtype=torch.long)
        else:
            # Compute actual lengths after downsampling
            input_features_lengths = input_features_mask.sum(-1)
            input_features_lengths = (input_features_lengths - 1) // 2 + 1
            input_features_mask = torch.arange(seq_len, device=input_features.device)[None, :] < input_features_lengths[:, None]

        # Conv front-end: (batch, num_mel_bins, seq_len) -> (batch, hidden_size, seq_len/2)
        inputs_embeds = F.gelu(self.conv1(input_features))
        inputs_embeds = F.gelu(self.conv2(inputs_embeds))
        inputs_embeds = inputs_embeds.permute(0, 2, 1)  # (batch, seq_len/2, hidden_size)

        # Add positional embeddings
        positions = torch.arange(inputs_embeds.size(1), device=inputs_embeds.device)
        hidden_states = inputs_embeds + self.embed_positions.weight[positions]
        hidden_states = F.dropout(hidden_states, p=self.dropout, training=self.training)

        # Create bidirectional attention mask
        attention_mask = create_bidirectional_mask(
            config=self.config,
            inputs_embeds=hidden_states,
            attention_mask=input_features_mask,
        )

        # Transformer stack with LayerDrop
        for layer in self.layers:
            # Apply LayerDrop during training
            drop = self.training and torch.rand(1).item() < self.layerdrop
            if not drop:
                hidden_states, _ = layer(hidden_states, attention_mask)

        # Average pooling (time/2) + LayerNorm
        hidden_states = hidden_states.permute(0, 2, 1)  # (batch, hidden_size, seq_len)
        hidden_states = self.avg_pooler(hidden_states)  # (batch, hidden_size, seq_len/2)
        hidden_states = hidden_states.permute(0, 2, 1)  # (batch, seq_len/2, hidden_size)
        hidden_states = self.layer_norm(hidden_states)

        return BaseModelOutputWithPooling(
            last_hidden_state=hidden_states,
            pooler_output=None,
        )

    def _get_feat_extract_output_lengths(self, input_lengths: torch.Tensor):
        """
        Computes the output length of the convolutional layers.
        """
        input_lengths = (input_lengths - 1) // 2 + 1
        output_lengths = (input_lengths - 2) // 2 + 1
        return input_lengths, output_lengths


class AudioFlamingo3MultiModalProjector(nn.Module):
    """
    Audio adaptor (small MLP) that projects AudioFlamingo3Encoder features
    to the LLM embedding space so they can replace `<sound>` tokens.
    """

    def __init__(self, config: AudioFlamingo3Config):
        super().__init__()
        audio_hidden_size = config.audio_config.hidden_size
        text_hidden_size = config.text_config.get("hidden_size", 4096) if isinstance(config.text_config, dict) else getattr(config.text_config, "hidden_size", 4096)

        self.linear_1 = nn.Linear(
            audio_hidden_size, text_hidden_size, bias=config.projector_bias
        )
        self.act = ACT2FN[config.projector_hidden_act]
        self.linear_2 = nn.Linear(
            text_hidden_size, text_hidden_size, bias=config.projector_bias
        )

    def forward(self, audio_features):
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
