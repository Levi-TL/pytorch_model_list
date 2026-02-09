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
import mindspore as ms
import mindspore.mint.nn as mint_nn
import mindspore.nn.functional as mint_nn_f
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
    return ms.mint.stack((-x2, x1), axis=-1).flatten(-2)


def rotate_half_llm(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return ms.mint.stack((-x2, x1), axis=-1).flatten(-2)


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
    cos = ms.mint.cat([m[i % 3] for i, m in enumerate(ms.mint.split(cos, mrope_section, axis=-1))], axis=-1).unsqueeze(
        unsqueeze_dim
    )
    sin = ms.mint.cat([m[i % 3] for i, m in enumerate(ms.mint.split(sin, mrope_section, axis=-1))], axis=-1).unsqueeze(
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
    q_embed = ms.mint.cat([q_embed, q_pass], axis=-1)
    k_embed = ms.mint.cat([k_embed, k_pass], axis=-1)

    return q_embed, k_embed


class Glm4RotaryEmbedding(ms.nn.Cell):
    """Implement Rotary Position Embedding"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.rope_theta = config.rope_theta if hasattr(config, "rope_theta") else 10000.0
        self.rope_scaling = getattr(config, "rope_scaling", None)

        # Get rotary embedding base frequencies
        inv_freq = 1.0 / (self.rope_theta ** (ms.mint.arange(0, self.head_dim // 2, 2, dtype=ms.float) / (self.head_dim // 2)))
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
        inv_freq_expanded = self.inv_freq[None, None, :, None].astype(ms.float32).expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].astype(ms.float32)  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.astype(ms.float32) @ position_ids_expanded.astype(ms.float32)).transpose(2, 3)
            emb = ms.mint.cat((freqs, freqs), axis=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.astype(dtype=x.dtype), sin.astype(dtype=x.dtype)


class Glm4MLP(ms.nn.Cell):
    """MLP module used in GLM4"""

    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_up_proj = mint_nn.Linear(self.hidden_size, self.intermediate_size * 2, has_bias=bias)
        self.down_proj = mint_nn.Linear(self.intermediate_size, self.hidden_size, has_bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        gate_up_states = self.gate_up_proj(x)
        gate_states, up_states = gate_up_states.chunk(2, axis=-1)
        return self.down_proj(self.act_fn(gate_states) * up_states)


class Glm4RMSNorm(ms.nn.Cell):
    """RMS normalization used in GLM4"""

    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = ms.Parameter(ms.mint.ones(hidden_size))

    def construct(self, x):
        x = x * ms.mint.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * self.weight


class Glm4vRMSNorm(Glm4RMSNorm):
    pass


class Glm4VisionMlp(ms.nn.Cell):
    """MLP module used in GLM4 vision model"""

    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.out_hidden_size = config.out_hidden_size
        self.gate_up_proj = mint_nn.Linear(self.hidden_size, self.intermediate_size * 2, has_bias=bias)
        self.down_proj = mint_nn.Linear(self.intermediate_size, self.hidden_size, has_bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        gate_up_states = self.gate_up_proj(x)
        gate_states, up_states = gate_up_states.chunk(2, axis=-1)
        return self.down_proj(self.act_fn(gate_states) * up_states)


class Glm4vVisionPatchEmbed(ms.nn.Cell):
    """Patch embedding for GLM4v vision model"""

    def __init__(self, config) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.embed_dim = config.hidden_size

        kernel_size = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = mint_nn.Conv3d(self.in_channels, self.embed_dim, kernel_size=kernel_size, stride=kernel_size)

    def construct(self, x):
        """Forward pass of patch embedding"""
        if x.ndim == 4:
            x = x.unsqueeze(1)  # Add temporal dimension if missing
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)  # [B, T*H*W, C]
        return x


class Glm4vVisionRotaryEmbedding(ms.nn.Cell):
    """Rotary position embedding for GLM4v vision model"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.theta = 10000.0
        inv_freq = 1.0 / (self.theta ** (ms.mint.arange(0, self.dim, 2, dtype=ms.float) / self.dim))
        self.register_buffer("inv_freq", inv_freq)

    def construct(self, max_seq_len):
        """Compute rotary embeddings for a given max sequence length"""
        positions = ms.mint.arange(max_seq_len, device=self.inv_freq.device).astype(ms.float32)
        freqs = positions[:, None] * self.inv_freq[None, :]
        emb = ms.mint.cat((freqs, freqs), axis=-1)
        return emb


class Glm4vVisionPatchMerger(ms.nn.Cell):
    """Patch merger for GLM4v vision model"""

    def __init__(self, dim: int, context_dim: int, hidden_act: str, bias: bool = False) -> None:
        super().__init__()
        self.proj = mint_nn.Linear(dim, dim, has_bias=bias)
        self.post_projection_norm = LayerNorm(dim)
        self.gate_proj = mint_nn.Linear(dim, context_dim, has_bias=bias)
        self.up_proj = mint_nn.Linear(dim, context_dim, has_bias=bias)
        self.down_proj = mint_nn.Linear(context_dim, dim, has_bias=bias)
        self.act1 = mint_nn_f.gelu()
        self.act_fn = ACT2FN[hidden_act]

    def construct(self, hidden_state: ms.Tensor) -> ms.Tensor:
        hidden_state = self.proj(hidden_state)
        hidden_state = self.act1(self.post_projection_norm(hidden_state))
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


class Glm4vVisionEmbeddings(ms.nn.Cell):
    """Embeddings for GLM4v vision model"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches
        self.position_embedding = mint_nn.Embedding(self.num_positions, self.embed_dim)

    def construct(self, embeddings, lengths, image_shapes, h_coords, w_coords) -> ms.Tensor:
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
            adapted_pos_embed = ms.mint.empty(0, hidden_size, device=device, dtype=pos_embed_weight.dtype)
        else:
            # Convert inputs to tensors if needed
            if isinstance(lengths, list):
                lengths = ms.Tensor(lengths, device=device, dtype=ms.int64)
            if not isinstance(image_shapes, ms.Tensor):
                image_shapes = ms.Tensor(image_shapes, device=device, dtype=ms.int64)

            # Prepare 2D position embedding
            orig_size_sq = pos_embed_weight.shape[0]
            orig_size = int(orig_size_sq**0.5)
            pos_embed_2d = (
                pos_embed_weight.view(orig_size, orig_size, hidden_size)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(device=device, dtype=ms.float32)
            )

            # Calculate target dimensions for each patch
            target_h = ms.mint.cat([image_shapes[i, 1].repeat(lengths[i]) for i in range(len(lengths))]).to(
                device=device, dtype=ms.float32
            )
            target_w = ms.mint.cat([image_shapes[i, 2].repeat(lengths[i]) for i in range(len(lengths))]).to(
                device=device, dtype=ms.float32
            )

            # Normalize coordinates to [-1, 1] range for grid_sample
            h_coords = h_coords.to(device=device, dtype=ms.float32)
            w_coords = w_coords.to(device=device, dtype=ms.float32)
            norm_w = ((w_coords + 0.5) / target_w) * 2 - 1
            norm_h = ((h_coords + 0.5) / target_h) * 2 - 1

            # Create sampling grid
            grid = ms.mint.stack((norm_w, norm_h), axis=-1).unsqueeze(0).unsqueeze(2)

            # Perform bicubic interpolation
            interpolated_embed_fp32 = mint_nn_f.grid_sample(
                pos_embed_2d, grid, mode="bicubic", align_corners=False, padding_mode="border"
            )

            # Reshape and convert back to original dtype
            adapted_pos_embed_fp32 = interpolated_embed_fp32.squeeze(0).squeeze(-1).permute(1, 0)
            adapted_pos_embed = adapted_pos_embed_fp32.astype(pos_embed_weight.dtype).to(embeddings.device)

        # Add adapted position encoding to embeddings
        embeddings = embeddings + adapted_pos_embed
        return embeddings


class Glm4vVisionAttention(ms.nn.Cell):
    """Attention module for GLM4v vision model"""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.attention_dropout = config.attention_dropout
        self.qkv = mint_nn.Linear(self.hidden_size, self.hidden_size * 3, has_bias=config.attention_bias)
        self.proj = mint_nn.Linear(self.hidden_size, self.hidden_size, has_bias=False)

    def construct(self, hidden_states, position_embeddings, cu_seqlens=None):
        """Forward pass of the attention module"""
        # Split query, key, value
        qkv = self.qkv(hidden_states)
        q, k, v = qkv.chunk(3, axis=-1)

        # Reshape for multi-head attention
        q = q.view(q.shape[0], -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(k.shape[0], -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(v.shape[0], -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Apply rotary position embedding
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

        # Calculate attention scores
        attn_scores = ms.mint.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn_probs = mint_nn_f.softmax(attn_scores, axis=-1)
        attn_probs = mint_nn_f.dropout(attn_probs, p=self.attention_dropout, training=self.training)

        # Apply attention weights
        attn_output = ms.mint.matmul(attn_probs, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(attn_output.shape[0], -1, self.hidden_size)

        # Output projection
        attn_output = self.proj(attn_output)
        return attn_output


class Glm4vVisionBlock(ms.nn.Cell):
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
        inv_freq_expanded = self.inv_freq[None, None, :, None].astype(ms.float32).expand(3, position_ids.shape[1], -1, 1)
        position_ids_expanded = position_ids[:, :, None, :].astype(ms.float32)  # shape (3, bs, 1, positions)

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.astype(ms.float32) @ position_ids_expanded.astype(ms.float32)).transpose(2, 3)
            emb = ms.mint.cat((freqs, freqs), axis=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.astype(dtype=x.dtype), sin.astype(dtype=x.dtype)


class Glm4vTextAttention(ms.nn.Cell):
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

        self.q_proj = mint_nn.Linear(self.hidden_size, self.num_heads * self.head_dim, has_bias=True)
        self.k_proj = mint_nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, has_bias=True)
        self.v_proj = mint_nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, has_bias=True)
        self.o_proj = mint_nn.Linear(self.num_heads * self.head_dim, self.hidden_size, has_bias=False)

    def construct(
        self,
        hidden_states: ms.Tensor,
        position_embeddings: tuple[ms.Tensor, ms.Tensor] | None = None,
        attention_mask: ms.Tensor | None = None,
        past_key_values: Cache | None = None,
        cache_position: ms.LongTensor | None = None,
        **kwargs,
    ) -> tuple[ms.Tensor, ms.Tensor | None]:
        bsz, q_len, _ = hidden_states.size()

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, -1, self.head_dim).transpose(1, 2)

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

        attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class Glm4vTextMLP(Glm4MLP):
    pass


class Glm4vTextDecoderLayer(ms.nn.Cell):
    """Decoder layer for GLM4v text model"""

    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = Glm4vTextAttention(config, layer_idx)
        self.mlp = Glm4vTextMLP(config)
        self.input_layernorm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_self_attn_layernorm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_mlp_layernorm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def construct(
        self,
        hidden_states: ms.Tensor,
        position_embeddings: tuple[ms.Tensor, ms.Tensor] | None = None,
        attention_mask: ms.Tensor | None = None,
        position_ids: ms.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        cache_position: ms.LongTensor | None = None,
        **kwargs,
    ) -> ms.FloatTensor:
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)

        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = self.post_self_attn_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_mlp_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states


class Glm4vModelOutputWithPast(ModelOutput):
    """Model output with past key values for GLM4v"""
    last_hidden_state: ms.Tensor
    past_key_values: Cache | None = None
    hidden_states: list[ms.Tensor] | None = None
    attentions: list[ms.Tensor] | None = None
    rope_deltas: ms.Tensor | None = None


class Glm4vVisionModel(ms.nn.Cell):
    """Vision model for GLM4v"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_size = config.patch_size

        self.embeddings = Glm4vVisionEmbeddings(config)
        self.patch_embed = Glm4vVisionPatchEmbed(config)

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Glm4vVisionRotaryEmbedding(head_dim // 2)

        self.blocks = ms.nn.CellList([Glm4vVisionBlock(config) for _ in range(config.depth)])
        self.merger = Glm4vVisionPatchMerger(
            dim=config.out_hidden_size,
            context_dim=config.intermediate_size,
            hidden_act=config.hidden_act
        )

        self.post_conv_layernorm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.downsample = mint_nn.Conv2d(
            in_channels=config.hidden_size,
            out_channels=config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
        )
        self.post_layernorm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.gradient_checkpointing = False
        self.post_init()

    def post_init(self):
        """Initialize weights and biases"""
        from mindspore.common.initializer import initializer, Normal, Ones, Zeros
        
        for name, module in self.cells_and_names():
            if isinstance(module, mint_nn.Linear):
                module.weight.set_data(initializer(Normal(mean=0.0, sigma=0.02), module.weight.shape, module.weight.dtype))
                if module.has_bias:
                    module.bias.set_data(initializer(Zeros(), module.bias.shape, module.bias.dtype))
            elif isinstance(module, mint_nn.Conv2d):
                module.weight.set_data(initializer(Normal(mean=0.0, sigma=0.02), module.weight.shape, module.weight.dtype))
                if module.has_bias:
                    module.bias.set_data(initializer(Zeros(), module.bias.shape, module.bias.dtype))
            elif isinstance(module, LayerNorm):
                module.gamma.set_data(initializer(Ones(), module.gamma.shape, module.gamma.dtype))
                if hasattr(module, "beta") and module.beta is not None:
                    module.beta.set_data(initializer(Zeros(), module.beta.shape, module.beta.dtype))
            elif isinstance(module, Glm4vRMSNorm):
                module.weight.set_data(initializer(Ones(), module.weight.shape, module.weight.dtype))

    def rot_pos_emb(self, grid_thw):
        """Compute rotary position embeddings"""
        pos_ids = []
        for t, h, w in grid_thw:
            hpos_ids = ms.mint.arange(h).unsqueeze(1).expand(-1, w)
            hpos_ids = hpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            hpos_ids = hpos_ids.permute(0, 2, 1, 3)
            hpos_ids = hpos_ids.flatten()

            wpos_ids = ms.mint.arange(w).unsqueeze(0).expand(h, -1)
            wpos_ids = wpos_ids.reshape(
                h // self.spatial_merge_size,
                self.spatial_merge_size,
                w // self.spatial_merge_size,
                self.spatial_merge_size,
            )
            wpos_ids = wpos_ids.permute(0, 2, 1, 3)
            wpos_ids = wpos_ids.flatten()
            pos_ids.append(ms.mint.stack([hpos_ids, wpos_ids], axis=-1).repeat(t, 1))
        pos_ids = ms.mint.cat(pos_ids, axis=0)
        max_grid_size = grid_thw[:, 1:].max()
        rotary_pos_emb_full = self.rotary_pos_emb(max_grid_size)
        rotary_pos_emb = rotary_pos_emb_full[pos_ids].flatten(1)
        return rotary_pos_emb, pos_ids

    def construct(self, hidden_states: ms.Tensor, grid_thw: ms.Tensor, **kwargs) -> ms.Tensor:
        """
        Args:
            hidden_states (`torch.Tensor` of shape `(seq_len, hidden_size)`):
                The final hidden states of the model.
            grid_thw (`torch.Tensor` of shape `(num_images_or_videos, 3)`):
                The temporal, height and width of feature shape of each image in LLM.

        Returns:
            `torch.Tensor`: hidden_states.
        """
        hidden_states = self.patch_embed(hidden_states)
        hidden_states = self.post_conv_layernorm(hidden_states)

        rotary_pos_emb, image_type_ids = self.rot_pos_emb(grid_thw)
        emb = ms.mint.cat((rotary_pos_emb, rotary_pos_emb), axis=-1)
        position_embeddings = (emb.cos(), emb.sin())

        cu_seqlens = ms.mint.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
            axis=0,
            # Select dtype based on the following factors:
            #  - FA2 requires that cu_seqlens_q must have dtype int32
            #  - torch.onnx.export requires that cu_seqlens_q must have same dtype as grid_thw
            dtype=grid_thw.dtype if ms.jit.is_tracing() else ms.int32,
        )
        cu_seqlens = mint_nn_f.pad(cu_seqlens, (1, 0), value=0)
        seqlens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
        hidden_states = self.embeddings(hidden_states, seqlens, grid_thw, image_type_ids[:, 0], image_type_ids[:, 1])

        for blk in self.blocks:
            hidden_states = blk(
                hidden_states,
                cu_seqlens=cu_seqlens,
                position_embeddings=position_embeddings,
            )

        hidden_states = self.post_layernorm(hidden_states)

        hidden_states = hidden_states.view(
            -1, self.spatial_merge_size, self.spatial_merge_size, hidden_states.shape[-1]
        )
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).view(-1, self.config.out_hidden_size)

        hidden_states = self.merger(hidden_states)
        return hidden_states


class Glm4vTextModel(ms.nn.Cell):
    """Text model for GLM4v"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.vocab_size = config.vocab_size
        self.embed_tokens = mint_nn.Embedding(self.vocab_size, config.hidden_size)
        self.layers = ms.nn.CellList([Glm4vTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = Glm4vRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Glm4vTextRotaryEmbedding(config)

        self.post_init()

    def post_init(self):
        """Initialize weights and biases"""
        from mindspore.common.initializer import initializer, Normal, Ones, Zeros
        
        for name, module in self.cells_and_names():
            if isinstance(module, mint_nn.Linear):
                module.weight.set_data(initializer(Normal(mean=0.0, sigma=0.02), module.weight.shape, module.weight.dtype))
                if module.has_bias:
                    module.bias.set_data(initializer(Zeros(), module.bias.shape, module.bias.dtype))
            elif isinstance(module, mint_nn.Embedding):
                module.weight.set_data(initializer(Normal(mean=0.0, sigma=0.02), module.weight.shape, module.weight.dtype))
            elif isinstance(module, Glm4vRMSNorm):
                module.weight.set_data(initializer(Ones(), module.weight.shape, module.weight.dtype))

    def construct(
        self,
        input_ids: ms.LongTensor | None = None,
        attention_mask: ms.Tensor | None = None,
        position_ids: ms.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: ms.FloatTensor | None = None,
        use_cache: bool | None = None,
        cache_position: ms.LongTensor | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        # torch.jit.trace() doesn't support cache objects in the output
        if use_cache and past_key_values is None and not ms.jit.is_tracing():
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = ms.mint.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        # the hard coded `3` is for temporal, height and width.
        if position_ids is None:
            position_ids = cache_position.view(1, 1, -1).expand(3, inputs_embeds.shape[0], -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None, ...].expand(3, position_ids.shape[0], -1)

        # Create the masks
        mask_kwargs = {
            "config": self.config,
            "input_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "cache_position": cache_position,
            "past_key_values": past_key_values,
            "position_ids": None,
        }
        causal_mask = create_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)

        for decoder_layer in self.layers:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = layer_outputs

        hidden_states = self.norm(hidden_states)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


class Glm4vModel(ms.nn.Cell):
    """GLM4v model"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.visual = Glm4vVisionModel(config.vision_config)
        self.language_model = Glm4vTextModel(config.text_config)
        self.rope_deltas = None

    def get_image_features(self, pixel_values: ms.FloatTensor, image_grid_thw: ms.LongTensor | None = None):
        """
        Encodes images into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input images.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
        """
        image_embeds = self.visual(pixel_values, grid_thw=image_grid_thw)
        split_sizes = (image_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        image_embeds = ms.mint.split(image_embeds, split_sizes)
        return image_embeds

    def get_rope_index(
        self,
        input_ids: ms.LongTensor | None = None,
        image_grid_thw: ms.LongTensor | None = None,
        video_grid_thw: ms.LongTensor | None = None,
        attention_mask: ms.Tensor | None = None,
    ) -> tuple[ms.LongTensor, ms.Tensor]:
        """
        Calculate the 3D rope index based on image and video's temporal, height and width in LLM.

        Args:
            input_ids (`torch.LongTensor` of shape `(batch_size, sequence_length)`):
                Indices of input sequence tokens in the vocabulary.
            image_grid_thw (`torch.LongTensor` of shape `(num_images, 3)`, *optional*):
                The temporal, height and width of feature shape of each image in LLM.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
            attention_mask (`torch.Tensor` of shape `(batch_size, sequence_length)`, *optional*):
                Mask to avoid performing attention on padding token indices.

        Returns:
            position_ids (`torch.LongTensor` of shape `(3, batch_size, sequence_length)`)
            mrope_position_deltas (`torch.Tensor` of shape `(batch_size)`)
        """

        spatial_merge_size = self.config.vision_config.spatial_merge_size
        image_token_id = self.config.image_token_id
        video_start_token_id = self.config.video_start_token_id
        video_end_token_id = self.config.video_end_token_id

        mrope_position_deltas = []
        if input_ids is not None and (image_grid_thw is not None or video_grid_thw is not None):
            total_input_ids = input_ids
            if attention_mask is None:
                attention_mask = ms.mint.ones_like(total_input_ids)
            position_ids = ms.mint.ones(
                3,
                input_ids.shape[0],
                input_ids.shape[1],
                dtype=input_ids.dtype,
                device=input_ids.device,
            )
            image_index, video_index = 0, 0
            video_group_index = 0
            attention_mask = attention_mask.to(total_input_ids.device)
            for i, input_ids in enumerate(total_input_ids):
                input_ids = input_ids[attention_mask[i] == 1]
                input_tokens = input_ids.tolist()

                input_token_type = []
                video_check_flg = False
                for token in input_tokens:
                    if token == video_start_token_id:
                        video_check_flg = True
                    elif token == video_end_token_id:
                        video_check_flg = False

                    if token == image_token_id and not video_check_flg:
                        input_token_type.append("image")
                    elif token == image_token_id and video_check_flg:
                        input_token_type.append("video")
                    else:
                        input_token_type.append("text")

                input_type_group = []
                for key, group in itertools.groupby(enumerate(input_token_type), lambda x: x[1]):
                    group = list(group)
                    start_index = group[0][0]
                    end_index = group[-1][0] + 1
                    input_type_group.append((key, start_index, end_index))

                llm_pos_ids_list = []
                video_frame_num = 1
                for modality_type, start_idx, end_idx in input_type_group:
                    st_idx = llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0

                    if modality_type == "image":
                        t, h, w = (
                            image_grid_thw[image_index][0],
                            image_grid_thw[image_index][1],
                            image_grid_thw[image_index][2],
                        )
                        llm_grid_t, llm_grid_h, llm_grid_w = (
                            t.item(),
                            h.item() // spatial_merge_size,
                            w.item() // spatial_merge_size,
                        )

                        t_index = ms.mint.arange(llm_grid_t).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()
                        h_index = ms.mint.arange(llm_grid_h).view(1, -1, 1).expand(llm_grid_t, -1, llm_grid_w).flatten()
                        w_index = ms.mint.arange(llm_grid_w).view(1, 1, -1).expand(llm_grid_t, llm_grid_h, -1).flatten()
                        llm_pos_ids_list.append(ms.mint.stack([t_index, h_index, w_index]) + st_idx)

                        image_index += 1
                        video_frame_num = 1

                    elif modality_type == "video":
                        t, h, w = (
                            video_frame_num,
                            video_grid_thw[video_index][1],
                            video_grid_thw[video_index][2],
                        )

                        llm_grid_t, llm_grid_h, llm_grid_w = (
                            t,
                            h.item() // spatial_merge_size,
                            w.item() // spatial_merge_size,
                        )

                        for t_idx in range(llm_grid_t):
                            t_index = ms.Tensor(t_idx).view(-1, 1).expand(-1, llm_grid_h * llm_grid_w).flatten()

                            h_index = ms.mint.arange(llm_grid_h).view(1, -1, 1).expand(1, -1, llm_grid_w).flatten()
                            w_index = ms.mint.arange(llm_grid_w).view(1, 1, -1).expand(1, llm_grid_h, -1).flatten()
                            llm_pos_ids_list.append(ms.mint.stack([t_index, h_index, w_index]) + st_idx)

                        video_group_index += 1

                        if video_group_index >= video_grid_thw[video_index][0]:
                            video_index += 1
                            video_group_index = 0

                        video_frame_num += 1

                    else:
                        text_len = end_idx - start_idx
                        llm_pos_ids_list.append(ms.mint.arange(text_len).view(1, -1).expand(3, -1) + st_idx)

                        video_frame_num = 1

                llm_positions = ms.mint.cat(llm_pos_ids_list, axis=1).reshape(3, -1)
                position_ids[..., i, attention_mask[i] == 1] = llm_positions.to(position_ids.device)
                mrope_position_deltas.append(llm_positions.max() + 1 - len(total_input_ids[i]))
            mrope_position_deltas = ms.Tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
            return position_ids, mrope_position_deltas
        else:
            if attention_mask is not None:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids.masked_fill(attention_mask == 0, 1)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
                max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[0]
                mrope_position_deltas = max_position_ids + 1 - attention_mask.shape[-1]
            else:
                position_ids = (
                    ms.mint.arange(input_ids.shape[1], device=input_ids.device)
                    .view(1, 1, -1)
                    .expand(3, input_ids.shape[0], -1)
                )
                mrope_position_deltas = ms.mint.zeros(
                    [input_ids.shape[0], 1],
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                )

            return position_ids, mrope_position_deltas

    def get_video_features(
        self, pixel_values_videos: ms.FloatTensor, video_grid_thw: ms.LongTensor | None = None
    ):
        """
        Encodes videos into continuous embeddings that can be forwarded to the language model.

        Args:
            pixel_values_videos (`torch.FloatTensor` of shape `(batch_size, num_channels, image_size, image_size)`):
                The tensors corresponding to the input videos.
            video_grid_thw (`torch.LongTensor` of shape `(num_videos, 3)`, *optional*):
                The temporal, height and width of feature shape of each video in LLM.
        """
        pixel_values_videos = pixel_values_videos.astype(self.visual.dtype)
        # reshape video_grid_thw -> [b, 3] -> [1, h, w] * frames
        temp_frames_hw = []
        for t, h, w in video_grid_thw:
            repeated_row = ms.Tensor([1, h.item(), w.item()]).unsqueeze(0).repeat(t, 1)
            temp_frames_hw.append(repeated_row)
        flattened_video_grid_thw = ms.mint.cat(temp_frames_hw, axis=0)
        video_embeds = self.visual(pixel_values_videos, grid_thw=flattened_video_grid_thw)
        split_sizes = (video_grid_thw.prod(-1) // self.visual.spatial_merge_size**2).tolist()
        video_embeds = ms.mint.split(video_embeds, split_sizes)
        return video_embeds

    def get_placeholder_mask(
        self,
        input_ids: ms.LongTensor,
        inputs_embeds: ms.FloatTensor,
        image_features: ms.FloatTensor | None = None,
        video_features: ms.FloatTensor | None = None,
    ):
        """
        Obtains multimodal placeholder mask from `input_ids` or `inputs_embeds`, and checks that the placeholder token count is
        equal to the length of multimodal features. If the lengths are different, an error is raised.
        """
        if input_ids is None:
            special_image_mask = inputs_embeds == self.language_model.embed_tokens(
                ms.Tensor(self.config.image_token_id, dtype=ms.int64, device=inputs_embeds.device)
            )
            special_image_mask = special_image_mask.all(-1)
            special_video_mask = inputs_embeds == self.language_model.embed_tokens(
                ms.Tensor(self.config.video_token_id, dtype=ms.int64, device=inputs_embeds.device)
            )
            special_video_mask = special_video_mask.all(-1)
        else:
            # GLM-4.1V and GLM-4.5V special_video_mask is special_image_mask
            special_image_mask = input_ids == self.config.image_token_id
            special_video_mask = input_ids == self.config.image_token_id

        n_image_tokens = special_image_mask.sum()
        special_image_mask = special_image_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if image_features is not None and inputs_embeds[special_image_mask].numel() != image_features.numel():
            raise ValueError(
                f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {image_features.shape[0]}"
            )

        n_video_tokens = special_video_mask.sum()
        special_video_mask = special_video_mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if video_features is not None and inputs_embeds[special_video_mask].numel() != video_features.numel():
            raise ValueError(
                f"Videos features and video tokens do not match: tokens: {n_video_tokens}, features {video_features.shape[0]}"
            )

        return special_image_mask, special_video_mask

    def construct(
        self,
        input_ids: ms.LongTensor | None = None,
        attention_mask: ms.Tensor | None = None,
        position_ids: ms.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: ms.FloatTensor | None = None,
        pixel_values: ms.Tensor | None = None,
        pixel_values_videos: ms.FloatTensor | None = None,
        image_grid_thw: ms.LongTensor | None = None,
        video_grid_thw: ms.LongTensor | None = None,
        cache_position: ms.LongTensor | None = None,
        **kwargs,
    ) -> Glm4vModelOutputWithPast:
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
            image_embeds = ms.mint.cat(image_embeds, axis=0).to(inputs_embeds.device, inputs_embeds.dtype)
            image_mask, _ = self.get_placeholder_mask(input_ids, inputs_embeds, image_features=image_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            video_embeds = ms.mint.cat(video_embeds, axis=0).to(inputs_embeds.device, inputs_embeds.dtype)
            _, video_mask = self.get_placeholder_mask(input_ids, inputs_embeds, video_features=video_embeds)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if position_ids is None:
            attention_mask_tensor = attention_mask
            if attention_mask_tensor is not None and attention_mask_tensor.ndim == 4:
                attention_mask_tensor = ms.mint.diagonal(attention_mask_tensor[:, 0], dim1=1, dim2=2)
                # Only apply conversion for floating point tensors (inverted masks)
                if attention_mask_tensor.dtype.is_floating_point:
                    attention_mask_tensor = attention_mask_tensor / ms.finfo(attention_mask_tensor.dtype).min
                    attention_mask_tensor = (1.0 - attention_mask_tensor).astype(ms.int32)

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
                position_ids = ms.mint.arange(seq_length, device=inputs_embeds.device)
                position_ids = position_ids.view(1, -1).expand(batch_size, -1)
                if cache_position is not None:  # otherwise `deltas` is an int `0`
                    delta = delta.repeat(batch_size // delta.shape[0], axis=0)
                position_ids = position_ids.add(delta)
                position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

        outputs = self.language_model(
            input_ids=None,
            position_ids=position_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            cache_position=cache_position,
            **kwargs,
        )

        return Glm4vModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            rope_deltas=self.rope_deltas,
        )


class Glm4vCausalLMOutputWithPast(ModelOutput):
    """Model output for GLM4v causal language model"""
    loss: ms.FloatTensor | None = None
    logits: ms.FloatTensor
    past_key_values: Cache | None = None
    hidden_states: list[ms.FloatTensor] | None = None
    attentions: list[ms.FloatTensor] | None = None
    rope_deltas: ms.Tensor | None = None


class Glm4vForConditionalGeneration(ms.nn.Cell):
    """GLM4v model for conditional generation"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model = Glm4vModel(config)
        self.lm_head = mint_nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, has_bias=False)

        # Tie the lm_head weights to the embed_tokens weights
        if config.text_config.tie_word_embeddings:
            self.lm_head.weight = self.model.language_model.embed_tokens.weight

        self.post_init()

    def post_init(self):
        """Initialize weights and biases"""
        from mindspore.common.initializer import initializer, Normal
        
        if not self.config.text_config.tie_word_embeddings:
            self.lm_head.weight.set_data(initializer(Normal(mean=0.0, sigma=0.02), self.lm_head.weight.shape, self.lm_head.weight.dtype))

    def loss_function(self, logits: ms.Tensor, labels: ms.Tensor, vocab_size: int) -> ms.Tensor:
        """Calculate the loss"""
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss = mint_nn_f.cross_entropy(
            shift_logits.view(-1, vocab_size),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return loss

    def construct(
        self,
        input_ids: ms.LongTensor | None = None,
        attention_mask: ms.Tensor | None = None,
        position_ids: ms.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: ms.FloatTensor | None = None,
        labels: ms.LongTensor | None = None,
        pixel_values: ms.Tensor | None = None,
        pixel_values_videos: ms.FloatTensor | None = None,
        image_grid_thw: ms.LongTensor | None = None,
        video_grid_thw: ms.LongTensor | None = None,
        cache_position: ms.LongTensor | None = None,
        logits_to_keep: int | ms.Tensor = 0,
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
        input_ids: ms.LongTensor | None,
        inputs_embeds: ms.Tensor | None = None,
    ) -> tuple[ms.Tensor, ms.Tensor]:
        """
        Get the number of images and videos for each sample to calculate the separation length of the sample tensor.
        """

        if inputs_embeds is not None:
            is_image = (
                inputs_embeds
                == self.model.language_model.embed_tokens(
                    ms.Tensor(self.config.image_start_token_id, dtype=ms.int64, device=inputs_embeds.device)
                )
            )[..., 0]
            is_video_start = (
                inputs_embeds
                == self.model.language_model.embed_tokens(
                    ms.Tensor(self.config.video_start_token_id, dtype=ms.int64, device=inputs_embeds.device)
                )
            )[..., 0]
            is_video_end = (
                inputs_embeds
                == self.model.language_model.embed_tokens(
                    ms.Tensor(self.config.video_end_token_id, dtype=ms.int64, device=inputs_embeds.device)
                )
            )[..., 0]
        else:
            is_image = input_ids == self.config.image_start_token_id
            is_video_start = input_ids == self.config.video_start_token_id
            is_video_end = input_ids == self.config.video_end_token_id

        # Cumulative sum to track if we're inside a video span
        # We'll assume well-formed video tags (i.e. matching starts and ends)
        video_level = (is_video_start.int() - is_video_end.int()).cumsum(axis=1)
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
