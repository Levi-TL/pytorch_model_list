# Copyright 2025 The ZhipuAI Inc. team and HuggingFace Inc. team. All rights reserved.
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

import itertools
from collections.abc import Callable

import numpy as np
import mindspore
import mindspore.mint as mint
import mindspore.nn as nn
import mindspore.nn.functional as F
from mindspore.nn import LayerNorm

from .utils import (
    Cache,
    DynamicCache,
    ModelOutput,
    BaseModelOutputWithPast,
    RopeParameters,
    create_causal_mask,
    eager_attention_forward,
    ACT2FN,
    maybe_autocast,
)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return mint.stack((-x2, x1), axis=-1).flatten(-2)


def rotate_half_llm(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return mint.stack((-x2, x1), axis=-1).flatten(-2)


def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    """Applies Rotary Position Embedding with Multimodal Sections to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        mrope_section(`List(int)`):
            Multimodal rope section is for channel dimension of temporal, height and width in rope calculation.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    mrope_section = mrope_section * 2
    cos = mint.cat([m[i % 3] for i, m in enumerate(mint.split(cos, mrope_section, axis=-1))], axis=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = mint.cat([m[i % 3] for i, m in enumerate(mint.split(sin, mrope_section, axis=-1))], axis=-1).unsqueeze(
        unsqueeze_dim
    )

    # Interleave them instead of usual shape
    cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, axis=-1)
    sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, axis=-1)

    # Keep half or full tensor for later concatenation
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]

    # Apply rotary embeddings on the first half or full tensor
    q_embed = (q_rot * cos) + (rotate_half_llm(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half_llm(k_rot) * sin)

    # Concatenate back to full shape
    q_embed = mint.cat([q_embed, q_pass], axis=-1)
    k_embed = mint.cat([k_embed, k_pass], axis=-1)

    return q_embed, k_embed


class Glm4RotaryEmbedding(nn.Cell):
    """Implement Rotary Position Embedding"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.rope_theta = config.rope_theta if hasattr(config, "rope_theta") else 10000.0
        self.rope_scaling = getattr(config, "rope_scaling", None)

        # Get rotary embedding base frequencies
        inv_freq = 1.0 / (self.rope_theta ** (mint.arange(0, self.head_dim // 2, 2, dtype=mindspore.float32) / (self.head_dim // 2)))
        self.register_buffer("inv_freq", inv_freq)

        # Attention scaling
        self.attention_scaling = 1.0

        if self.rope_scaling is not None:
            scaling_type = self.rope_scaling["type"]
            if scaling_type == "linear":
                self.scaling_factor = self.rope_scaling["factor"]
            elif scaling_type == "dynamic":
                self.scaling_factor = None
            else:
                raise ValueError(f"Unknown rope scaling type: {scaling_type}")
        else:
            self.scaling_factor = None

    def construct(self, x, position_ids):
        """Compute rotary embeddings"""
        inv_freq_expanded = self.inv_freq[None, None, :, None].astype(mindspore.float32).expand_dims(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].astype(mindspore.float32)  # shape (3, bs, 1, positions)

        device_type = x.device if isinstance(x.device, str) and x.device != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.astype(mindspore.float32) @ position_ids_expanded.astype(mindspore.float32)).swapaxes(2, 3)
            emb = mint.cat((freqs, freqs), axis=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.astype(dtype=x.dtype), sin.astype(dtype=x.dtype)


class Glm4MLP(nn.Cell):
    """MLP module used in GLM4"""

    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_up_proj = nn.Linear(self.hidden_size, self.intermediate_size * 2, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        gate_up_states = self.gate_up_proj(x)
        gate_states, up_states = gate_up_states.chunk(2, axis=-1)
        return self.down_proj(self.act_fn(gate_states) * up_states)


class Glm4RMSNorm(nn.Cell):
    """RMS normalization used in GLM4"""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = mindspore.Parameter(mint.ones(hidden_size))

    def construct(self, x):
        x = x * mint.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight


class Glm4vRMSNorm(Glm4RMSNorm):
    pass


class Glm4VisionMlp(nn.Cell):
    """MLP module used in GLM4 vision model"""

    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.out_hidden_size = config.out_hidden_size
        self.gate_up_proj = nn.Linear(self.hidden_size, self.intermediate_size * 2, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        gate_up_states = self.gate_up_proj(x)
        gate_states, up_states = gate_up_states.chunk(2, axis=-1)
        return self.down_proj(self.act_fn(gate_states) * up_states)


class Glm4vVisionPatchEmbed(nn.Cell):
    """Patch embedding for GLM4v vision model"""

    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size)

    def construct(self, x):
        """Forward pass of patch embedding"""
        if x.ndim == 4:
            x = x.unsqueeze(1)  # Add temporal dimension if missing
        x = self.proj(x)
        x = x.flatten(2).swapaxes(1, 2)  # [B, T*H*W, C]
        return x


class Glm4vVisionRotaryEmbedding(nn.Cell):
    """Rotary position embedding for GLM4v vision model"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.theta = 10000.0
        inv_freq = 1.0 / (self.theta ** (mint.arange(0, self.dim, 2, dtype=mindspore.float32) / self.dim))
        self.register_buffer("inv_freq", inv_freq)

    def construct(self, max_seq_len):
        """Compute rotary embeddings for a given max sequence length"""
        positions = mint.arange(max_seq_len, device=self.inv_freq.device).astype(mindspore.float32)
        freqs = positions[:, None] * self.inv_freq[None, :]
        emb = mint.cat((freqs, freqs), axis=-1)
        return emb


class Glm4vVisionPatchMerger(nn.Cell):
    """Patch merger for GLM4v vision model"""

    def __init__(self, dim: int, context_dim: int, hidden_act: str, bias: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.post_projection_norm = LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, context_dim, bias=bias)
        self.up_proj = nn.Linear(dim, context_dim, bias=bias)
        self.down_proj = nn.Linear(context_dim, dim, bias=bias)
        self.act1 = nn.GELU()
        self.act_fn = ACT2FN[hidden_act]

    def construct(self, hidden_state: mindspore.Tensor) -> mindspore.Tensor:
        hidden_state = self.proj(hidden_state)
        hidden_state = self.act1(self.post_projection_norm(hidden_state))
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Glm4vVisionEmbeddings(nn.Cell):
    """Embeddings for GLM4v vision model"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.position_embedding = nn.Embedding(self.num_positions, self.embed_dim)

    def construct(self, embeddings, lengths, image_shapes, h_coords, w_coords) -> mindspore.Tensor:
        """
        Forward pass with integrated position encoding adaptation using 2D interpolation.

        Args:
            embeddings: Input embeddings tensor
            lengths (torch.Tensor): Sequence lengths for each image in the batch.
            image_shapes (torch.Tensor): Tensor of shape [batch_size, 3] representing the image shapes (t, h, w).
            h_coords (torch.Tensor): Tensor of shape [total_seq] representing the h coordinate for each patch.
            w_coords (torch.Tensor): Tensor of shape [total_seq] representing the w coordinate for each patch.

        Returns:
            torch.Tensor: Embeddings with adapted position encoding added.
        """
        # Get position embedding parameters
        pos_embed_weight = self.position_embedding.weight
        hidden_size = pos_embed_weight.shape[1]
        total_seq = h_coords.shape[0]
        device = pos_embed_weight.device

        # Move coordinates to correct device
        h_coords, w_coords = h_coords.to(device), w_coords.to(device)

        # Handle empty sequence case
        if total_seq == 0:
            adapted_pos_embed = mint.empty((0, hidden_size), device=device, dtype=pos_embed_weight.dtype)
        else:
            # Convert inputs to tensors if needed
            if isinstance(lengths, list):
                lengths = mindspore.tensor(lengths, device=device, dtype=mindspore.int64)
            if not isinstance(image_shapes, mindspore.Tensor):
                image_shapes = mindspore.tensor(image_shapes, device=device, dtype=mindspore.int64)

            # Prepare 2D position embedding
            orig_size_sq = pos_embed_weight.shape[0]
            orig_size = int(orig_size_sq**0.5)
            pos_embed_2d = (
                pos_embed_weight.view(orig_size, orig_size, hidden_size)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=device, dtype=mindspore.float32)
            )

            # Calculate target dimensions for each patch
            target_h = mint.cat([image_shapes[i, 1].repeat(lengths[i]) for i in range(len(lengths))]).to(
                device=device, dtype=mindspore.float32
            )
            target_w = mint.cat([image_shapes[i, 2].repeat(lengths[i]) for i in range(len(lengths))]).to(
                device=device, dtype=mindspore.float32
            )

            # Normalize coordinates to [-1, 1] range for grid_sample
            h_coords = h_coords.to(device=device, dtype=mindspore.float32)
            w_coords = w_coords.to(device=device, dtype=mindspore.float32)
            norm_w = ((w_coords + 0.5) / target_w) * 2 - 1
            norm_h = ((h_coords + 0.5) / target_h) * 2 - 1

            # Create sampling grid
            grid = mint.stack((norm_w, norm_h), axis=-1).unsqueeze(0).unsqueeze(2)

            # Perform bicubic interpolation
            interpolated_embed_fp32 = F.grid_sample(
                pos_embed_2d, grid, mode="bicubic", align_corners=False, padding_mode="border"
            )

            # Reshape and convert back to original dtype
            adapted_pos_embed_fp32 = interpolated_embed_fp32.squeeze(0).squeeze(-1).permute(1, 0)
            adapted_pos_embed = adapted_pos_embed_fp32.astype(pos_embed_weight.dtype).to(embeddings.device)

        # Add adapted position encoding to embeddings
        embeddings = embeddings + adapted_pos_embed
        return embeddings


class Glm4vVisionAttention(nn.Cell):
    """Attention module for GLM4v vision model"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.attention_dropout = config.attention_dropout
        self.qkv = nn.Linear(self.hidden_size, self.hidden_size * 3, bias=config.attention_bias)
        self.proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)

    def construct(self, hidden_states, position_embeddings, cu_seqlens=None):
        """Forward pass of the attention module"""
        # Split query, key, value
        qkv = self.qkv(hidden_states)
        q, k, v = qkv.chunk(3, axis=-1)

        # Reshape for multi-head attention
        q = q.view(q.shape[0], -1, self.num_heads, self.head_dim).swapaxes(1, 2)
        k = k.view(k.shape[0], -1, self.num_heads, self.head_dim).swapaxes(1, 2)
        v = v.view(v.shape[0], -1, self.num_heads, self.head_dim).swapaxes(1, 2)

        # Apply rotary position embedding
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

        # Calculate attention scores
        attn_scores = mint.matmul(q, k.swapaxes(-2, -1)) * (self.head_dim ** -0.5)
        attn_probs = F.softmax(attn_scores, axis=-1)
        attn_probs = F.dropout(attn_probs, p=self.attention_dropout, training=self.training)

        # Apply attention weights
        attn_output = mint.matmul(attn_probs, v)
        attn_output = attn_output.swapaxes(1, 2).reshape(attn_output.shape[0], -1, self.hidden_size)

        # Output projection
        attn_output = self.proj(attn_output)
        return attn_output


class Glm4vVisionBlock(nn.Cell):
    """Vision block for GLM4v vision model"""

    def __init__(self, config):
        super().__init__()
        self.norm1 = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attn = Glm4vVisionAttention(config)
        self.mlp = Glm4VisionMlp(config, bias=False)

    def construct(self, hidden_states, position_embeddings=None, cu_seqlens=None):
        """Forward pass of the vision block"""
        residual = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attn(hidden_states, position_embeddings, cu_seqlens)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Glm4vTextRotaryEmbedding(Glm4RotaryEmbedding):
    """Rotary embedding for GLM4v text model"""

    def construct(self, x, position_ids):
        """Compute rotary embeddings for GLM4v text model"""
        # In contrast to other models, GLM4V different position ids for the grids
        # So we expand the inv_freq to shape (3, ...)
        inv_freq_expanded = self.inv_freq[None, None, :, None].astype(mindspore.float32).expand_dims(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].astype(mindspore.float32)  # shape (3, bs, 1, positions)

        device_type = x.device if isinstance(x.device, str) and x.device != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.astype(mindspore.float32) @ position_ids_expanded.astype(mindspore.float32)).swapaxes(2, 3)
            emb = mint.cat((freqs, freqs), axis=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.astype(dtype=x.dtype), sin.astype(dtype=x.dtype)


class Glm4vTextAttention(nn.Cell):
    """Attention module for GLM4v text model"""

    def __init__(self, config, layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx

        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.is_causal = True
        self.attention_dropout = config.attention_dropout
        self.rope_parameters = config.rope_parameters
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

    def construct(
        self,
        hidden_states: mindspore.Tensor,
        position_embeddings: tuple[mindspore.Tensor, mindspore.Tensor] | None = None,
        attention_mask: mindspore.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: mindspore.LongTensor | None = None,
        **kwargs,
    ) -> tuple[mindspore.Tensor, mindspore.Tensor | None]:
        bsz, q_len, _ = hidden_states.shape

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).swapaxes(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).swapaxes(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).swapaxes(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_multimodal_rotary_pos_emb(
            query_states, key_states, cos, sin, self.rope_parameters["mrope_section"]
        )

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}  # Specific to RoPE models
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        # Use our own eager attention implementation
        attn_output, attn_weights = eager_attention_forward(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(bsz, q_len, -1)
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Glm4vTextMLP(Glm4MLP):
    """Text MLP module for GLM4v"""

    def __init__(self, config, bias: bool = False):
        super().__init__(config, bias=bias)
        self.fc1 = nn.Linear(config.hidden_size, config.intermediate_size, bias=bias)
        self.fc2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=bias)
        self.activation_fn = ACT2FN[config.hidden_act]


class Glm4vTextBlock(nn.Cell):
    """Transformer block for GLM4v text model"""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.attention = Glm4vTextAttention(config, layer_idx)
        self.feed_forward = Glm4vTextMLP(config, bias=False)
        self.attention_norm = Glm4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feed_forward_norm = Glm4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def construct(
        self,
        hidden_states: mindspore.Tensor,
        attention_mask: mindspore.Tensor | None = None,
        position_ids: mindspore.Tensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool = False,
        cache_position: mindspore.Tensor | None = None,
    ):
        residual = hidden_states
        hidden_states = self.attention_norm(hidden_states)
        hidden_states, self_attn_weights = self.attention(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.feed_forward_norm(hidden_states)
        hidden_states = self.feed_forward(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Glm4vTextModel(nn.Cell):
    """Text model for GLM4v"""

    def __init__(self, config):
        super().__init__()
        self.padding_side = "left"
        self.torch_dtype = mindspore.float32
        self.device = mindspore.device("cpu")
        self.attention_structure = None

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.CellList([Glm4vTextBlock(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = Glm4RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Glm4vTextRotaryEmbedding(config)

    def get_position_ids(self, input_ids, device):
        """Get position IDs considering image tokens"""
        return input_ids


class Glm4vModel(nn.Cell):
    """GLM4v model that combines vision and text"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vision_model = None  # Placeholder for actual vision model
        self.language_model = Glm4vTextModel(config.text_config)
        self.rope_deltas = None

    def get_image_features(self, pixel_values, image_grid_thw):
        """Get image features from vision encoder"""
        pass

    def get_video_features(self, pixel_values_videos, video_grid_thw):
        """Get video features from vision encoder"""
        pass

    def get_rope_index(self, input_ids, image_grid_thw, video_grid_thw, attention_mask=None):
        """Get RoPE index"""
        pass

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        """Get placeholder mask for images and videos"""
        pass

    def construct(
        self,
        input_ids: mindspore.LongTensor | None = None,
        attention_mask: mindspore.Tensor | None = None,
        position_ids: mindspore.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: mindspore.FloatTensor | None = None,
        pixel_values: mindspore.Tensor | None = None,
        pixel_values_videos: mindspore.FloatTensor | None = None,
        image_grid_thw: mindspore.LongTensor | None = None,
        video_grid_thw: mindspore.LongTensor | None = None,
        cache_position: mindspore.LongTensor | None = None,
        **kwargs,
    ) -> ModelOutput:
        r"""
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.language_model.embed_tokens(input_ids)

        if pixel_values is not None:
            image_embeds = self.get_image_features(pixel_values, image_grid_thw)
            image_embeds = mint.cat(image_embeds, axis=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = mint.cat(video_embeds, axis=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            attention_mask_tensor = attention_mask
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = mint.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / mint.finfo(attention_mask_tensor.dtype).min
                    attention_mask_tensor = (1.0 - attention_mask_tensor).astype(mindspore.int32)

            # Calculate RoPE index once per generation in the pre-fill stage only.
            prefill_stage = (past_key_values is None or past_key_values.get_seq_length() == 0)
            if prefill_stage or self.rope_deltas is None:
                position_ids, rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask=attention_mask_tensor,
                )
                self.rope_deltas = rope_deltas
            # then use the prev pre-calculated rope-deltas to get the correct position ids
            else:
                batch_size, seq_length, _ = inputs_embeds.shape
                delta = (
                    (cache_position[0] + self.rope_deltas).to(inputs_embeds.device)
                    if cache_position is not None
                    else 0
                )
                position_ids = mint.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand_dims(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat(batch_size // delta.shape[0], axis=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand_dims(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        return ModelOutput(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )


class Glm4vModelOutputWithPast(ModelOutput):
    """Model output for GLM4v"""
    last_hidden_state: mindspore.Tensor | None = None
    past_key_values: Cache | None = None
    hidden_states: list[mindspore.Tensor] | None = None
    attentions: list[mindspore.Tensor] | None = None
    rope_deltas: mindspore.Tensor | None = None


class Glm4vCausalLMOutputWithPast(ModelOutput):
    """Model output for GLM4v causal language model"""
    loss: mindspore.Tensor | None = None
    logits: mindspore.Tensor
    past_key_values: Cache | None = None
    hidden_states: list[mindspore.Tensor] | None = None
    attentions: list[mindspore.Tensor] | None = None
    rope_deltas: mindspore.Tensor | None = None


class Glm4vForConditionalGeneration(nn.Cell):
    """GLM4v model for conditional generation"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Glm4vModel(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)

        # Tie the lm_head weights to the embed_tokens weights
        if config.text_config.tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

        self.post_init()

    def post_init(self):
        """Initialize weights and biases"""
        if not self.config.text_config.tie_word_embeddings:
            mindspore.common.initializer.Normal(mean=0.0, sigma=0.02)(self.lm_head.weight)

    def loss_function(self, logits: mindspore.Tensor, labels: mindspore.Tensor, vocab_size: int) -> mindspore.Tensor:
        """Calculate the loss"""
        shift_logits = logits[..., :-1, :].reshape(-1, vocab_size)
        shift_labels = labels[..., 1:].reshape(-1)
        loss = F.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return loss

    def construct(
        self,
        input_ids: mindspore.LongTensor | None = None,
        attention_mask: mindspore.Tensor | None = None,
        position_ids: mindspore.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: mindspore.FloatTensor | None = None,
        labels: mindspore.LongTensor | None = None,
        pixel_values: mindspore.Tensor | None = None,
        pixel_values_videos: mindspore.FloatTensor | None = None,
        image_grid_thw: mindspore.LongTensor | None = None,
        video_grid_thw: mindspore.LongTensor | None = None,
        cache_position: mindspore.LongTensor | None = None,
        logits_to_keep: int | mindspore.Tensor = 0,
        **kwargs,
    ) -> Glm4vCausalLMOutputWithPast:
        r"""
        labels (`torch.LongTensor` of shape `(batch_size, sequence_length)`, *optional*):
            Labels for computing the masked language modeling loss. Indices should either be in `[0, ...,
            config.vocab_size]` or -100. Tokens with indices set to `-100` are ignored (masked), the loss is only
            computed for the tokens with labels in `[0, ..., config.vocab_size]`.
        image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
            The temporal, height and width of feature shape of each image in LLM.
        video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
            The temporal, height and width of feature shape of each video in LLM.
        """
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state

        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size)

        return Glm4vCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=outputs.rope_deltas,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        attention_mask=None,
        inputs_embeds=None,
        cache_position=None,
        position_ids=None,
        use_cache=True,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        is_first_iteration=False,
        **kwargs,
    ):
        # Overwritten -- in specific circumstances we don't want to forward image inputs to the model

        model_inputs = {
            "input_ids": input_ids,
            "past_key_values": past_key_values,
            "attention_mask": attention_mask,
            "inputs_embeds": inputs_embeds,
            "cache_position": cache_position,
            "position_ids": position_ids,
            "use_cache": use_cache,
            "is_first_iteration": is_first_iteration,
            **kwargs,
        }

        if is_first_iteration:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["pixel_values_videos"] = pixel_values_videos
            model_inputs["image_grid_thw"] = image_grid_thw
            model_inputs["video_grid_thw"] = video_grid_thw

        # GLM-4.1V position_ids are prepareed with rope_deltas in forward
        model_inputs["position_ids"] = None

        if not is_first_iteration and use_cache:
            model_inputs["pixel_values"] = None
            model_inputs["pixel_values_videos"] = None

        return model_inputs

    def _get_image_nums_and_video_nums(
        self,
        input_ids: mindspore.LongTensor | None,
        inputs_embeds: mindspore.Tensor | None = None,
    ) -> tuple[mindspore.Tensor, mindspore.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        """

        if inputs_embeds is not None:
            is_image = (
                inputs_embeds
                == self.model.language_model.embed_tokens(
                    mindspore.tensor(self.config.image_start_token_id, dtype=mindspore.int64, device=inputs_embeds.device)
                )
            )[..., 0]
            is_video_start = (
                inputs_embeds
                == self.model.language_model.embed_tokens(
                    mindspore.tensor(self.config.video_start_token_id, dtype=mindspore.int64, device=inputs_embeds.device)
                )
            )[..., 0]
            is_video_end = (
                inputs_embeds
                == self.model.language_model.embed_tokens(
                    mindspore.tensor(self.config.video_end_token_id, dtype=mindspore.int64, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            is_image = input_ids == self.config.image_start_token_id
            is_video_start = input_ids == self.config.video_start_token_id
            is_video_end = input_ids == self.config.video_end_token_id

        # Cumulative sum to track if we're inside a video span
        # We'll assume well-formed video tags (i.e. matching starts and ends)
        video_level = mint.cumsum(is_video_start.astype(mindspore.int32) - is_video_end.astype(mindspore.int32), axis=1)
        inside_video = video_level > 0  # shape (batch_size, seq_length)

        # Mask out image tokens that are inside video spans
        standalone_images = is_image & (~inside_video)

        # Count per batch
        image_counts = standalone_images.sum(axis=1)
        video_counts = is_video_start.sum(axis=1)

        return image_counts, video_counts


__all__ = [
    "Glm4vVisionConfig",
    "Glm4vTextConfig",
    "Glm4vConfig",
    "Glm4vVisionModel",
    "Glm4vTextModel",
    "Glm4vModel",
    "Glm4vForConditionalGeneration",
    "Glm4vProcessor",
    "Glm4vImageProcessor",
]
