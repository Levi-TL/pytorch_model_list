# Copyright 2023 The Salesforce Authors and The HuggingFace Team. All rights reserved.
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
"""MindSpore BLIP-2 model."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

try:
    from typing import Unpack
except ImportError:
    from typing_extensions import Unpack

import mindspore
import mindspore.nn as nn
import mindspore.mint as mint
import mindspore.ops as ops
from mindspore import Parameter

from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    GradientCheckpointingLayer,
    GenerationMixin,
    PreTrainedModel,
    TransformersKwargs,
    apply_chunking_to_forward,
    auto_docstring,
    can_return_tuple,
    capture_outputs,
    filter_out_non_signature_kwargs,
    init,
    logging,
    merge_with_config_defaults,
    torch_int,
    invert_attention_mask,
)
from .utils import (
    BaseModelOutput,
    BaseModelOutputWithPast,
    BaseModelOutputWithPastAndCrossAttentions,
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndCrossAttentions,
    BaseModelOutputWithVisionQformerOutputs,
    Blip2ForConditionalGenerationModelOutput,
    Blip2ImageTextMatchingModelOutput,
    Blip2TextModelOutput,
    Blip2VisionModelOutput,
    ModelOutput,
    OutputRecorder,
    Seq2SeqLMOutput,
)
from .auto_stub import AutoModelForCausalLM, AutoModelForSeq2SeqLM
from .configuration_blip_2 import Blip2Config, Blip2QFormerConfig, Blip2VisionConfig


logger = logging.get_logger(__name__)


# Adapted from transformers - eager attention for BLIP (no fp32 cast on attn weights)
def _eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    scaling=1.0,
    dropout=0.0,
    **kwargs,
):
    attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights, dim=-1)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout)
    attn_output = mint.matmul(attn_weights, value)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


# Copied from transformers.models.blip.modeling_blip.BlipVisionEmbeddings with Blip->Blip2
class Blip2VisionEmbeddings(nn.Cell):
    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size

        self.class_embedding = Parameter(mint.randn(1, 1, self.embed_dim))
        self.patch_embedding = mint.nn.Conv2d(
            in_channels=3,
            out_channels=self.embed_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )

        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1

        self.position_embedding = Parameter(mint.randn(1, self.num_positions, self.embed_dim))

    def interpolate_pos_encoding(self, embeddings, height: int, width: int):
        """
        This method allows to interpolate the pre-trained position encodings, to be able to use the model on higher resolution
        images. torch.jit.is_tracing() replaced with False per conversion rules.
        """
        num_patches = embeddings.shape[1] - 1
        num_positions = self.position_embedding.shape[1] - 1

        if not False and num_patches == num_positions and height == width:
            return self.position_embedding

        class_pos_embed = self.position_embedding[:, :1]
        patch_pos_embed = self.position_embedding[:, 1:]

        dim = embeddings.shape[-1]

        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_num_positions = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, sqrt_num_positions, sqrt_num_positions, dim)
        patch_pos_embed = patch_pos_embed.transpose(0, 3, 1, 2)

        # mint resize 2D (align with PyTorch F.interpolate)
        try:
            patch_pos_embed = mint.ops.interpolate(
                patch_pos_embed,
                size=(new_height, new_width),
                mode="bicubic",
                align_corners=False,
            )
        except (AttributeError, TypeError):
            return mint.cat(
                (class_pos_embed, self.position_embedding[:, 1 : 1 + num_patches, :]),
                dim=1,
            )

        patch_pos_embed = patch_pos_embed.transpose(0, 2, 3, 1).reshape(1, -1, dim)

        return mint.cat((class_pos_embed, patch_pos_embed), dim=1)

    def construct(self, pixel_values, interpolate_pos_encoding: bool = False):
        batch_size, _, height, width = pixel_values.shape
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.astype(target_dtype))
        patch_embeds = patch_embeds.flatten(2).transpose(0, 2, 1)
        class_embeds = mint.broadcast_to(
            self.class_embedding.astype(target_dtype),
            (batch_size, 1, self.embed_dim),
        )
        embeddings = mint.cat([class_embeds, patch_embeds], dim=1)
        if interpolate_pos_encoding:
            position_embedding = self.interpolate_pos_encoding(embeddings, height, width)
        else:
            position_embedding = self.position_embedding
        embeddings = embeddings + position_embedding[:, : embeddings.shape[1], :].astype(target_dtype)
        return embeddings


class Blip2Attention(nn.Cell):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim} and `num_heads`:"
                f" {self.num_heads})."
            )
        self.scale = self.head_dim**-0.5
        self.is_causal = False
        self.attention_dropout = getattr(config, "attention_dropout", 0.0)

        self.qkv = mint.nn.Linear(self.embed_dim, 3 * self.embed_dim, bias=False)

        if getattr(config, "qkv_bias", True):
            q_bias = Parameter(mint.zeros(self.embed_dim))
            v_bias = Parameter(mint.zeros(self.embed_dim))
            qkv_bias = mint.cat((q_bias, mint.zeros_like(v_bias), v_bias))
            self.qkv.bias = Parameter(qkv_bias)

        self.projection = mint.nn.Linear(self.embed_dim, self.embed_dim)

    def construct(self, hidden_states, **kwargs):
        """Input shape: Batch x Time x Channel"""
        bsz, tgt_len, embed_dim = hidden_states.shape

        mixed_qkv = self.qkv(hidden_states)
        mixed_qkv = mixed_qkv.reshape(bsz, tgt_len, 3, self.num_heads, self.head_dim).transpose(2, 0, 3, 1, 4)
        query_states, key_states, value_states = mixed_qkv[0], mixed_qkv[1], mixed_qkv[2]

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            getattr(self.config, "_attn_implementation", "eager"),
            _eager_attention_forward,
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=None,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scale,
            **kwargs,
        )

        attn_output = attn_output.reshape(bsz, tgt_len, -1)
        attn_output = self.projection(attn_output)

        return attn_output, attn_weights


# Copied from transformers.models.blip.modeling_blip.BlipMLP
class Blip2MLP(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN.get(config.hidden_act, ACT2FN.get("gelu"))
        self.fc1 = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = mint.nn.Linear(config.intermediate_size, config.hidden_size)

    def construct(self, hidden_states):
        hidden_states = self.fc1(hidden_states)
        hidden_states = self.activation_fn(hidden_states)
        hidden_states = self.fc2(hidden_states)
        return hidden_states


# Copied from transformers.models.blip.modeling_blip.BlipEncoderLayer with Blip->Blip2
class Blip2EncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = Blip2Attention(config)
        self.layer_norm1 = mint.nn.LayerNorm((self.embed_dim,), eps=config.layer_norm_eps)
        self.mlp = Blip2MLP(config)
        self.layer_norm2 = mint.nn.LayerNorm((self.embed_dim,), eps=config.layer_norm_eps)

    def construct(self, hidden_states, **kwargs):
        residual = hidden_states

        hidden_states = self.layer_norm1(hidden_states)
        hidden_states, _ = self.self_attn(hidden_states=hidden_states, **kwargs)
        hidden_states = hidden_states + residual
        residual = hidden_states
        hidden_states = self.layer_norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)

        hidden_states = hidden_states + residual

        return hidden_states


@auto_docstring
class Blip2PreTrainedModel(PreTrainedModel):
    config_class = Blip2Config
    base_model_prefix = "blip"
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    _supports_attention_backend = True
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _no_split_modules = [
        "Blip2Attention",
        "Blip2QFormerMultiHeadAttention",
        "Blip2EncoderLayer",
        "Blip2TextEmbeddings",
        "T5Block",
        "OPTDecoderLayer",
    ]
    _skip_keys_device_placement = "past_key_values"

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    def _init_weights(self, module):
        """Initialize the weights"""
        std = self.config.initializer_range
        if isinstance(module, Blip2VisionEmbeddings):
            init.trunc_normal_(module.position_embedding, mean=0.0, std=std)
            init.trunc_normal_(module.class_embedding, mean=0.0, std=std)
        elif isinstance(
            module,
            (
                Blip2Model,
                Blip2TextModelWithProjection,
                Blip2VisionModelWithProjection,
                Blip2ForConditionalGeneration,
                Blip2ForImageTextRetrieval,
            ),
        ):
            init.zeros_(module.query_tokens)
        elif isinstance(module, Blip2TextEmbeddings):
            ar = mint.arange(module.position_ids.shape[-1]).reshape(1, -1)
            init.copy_(module.position_ids, ar)


# Copied from transformers.models.blip.modeling_blip.BlipEncoder with Blip->Blip2
class Blip2Encoder(nn.Cell):
    """
    Transformer encoder consisting of `config.num_hidden_layers` self attention layers. Each layer is a
    [`Blip2EncoderLayer`].
    """

    def __init__(self, config: Blip2VisionConfig):
        super().__init__()
        self.config = config
        self.layers = nn.CellList([Blip2EncoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.gradient_checkpointing = False

    def construct(self, inputs_embeds, **kwargs):
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states, **kwargs)

        return BaseModelOutput(last_hidden_state=hidden_states)


@auto_docstring
class Blip2VisionModel(Blip2PreTrainedModel):
    main_input_name = "pixel_values"
    input_modalities = ("image",)
    config_class = Blip2VisionConfig

    def __init__(self, config: Blip2VisionConfig):
        super().__init__(config)
        self.config = config
        embed_dim = config.hidden_size

        self.embeddings = Blip2VisionEmbeddings(config)
        self.encoder = Blip2Encoder(config)
        self.post_layernorm = mint.nn.LayerNorm((embed_dim,), eps=config.layer_norm_eps)

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def construct(
        self,
        pixel_values=None,
        interpolate_pos_encoding: bool = False,
        **kwargs,
    ):
        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)

        encoder_outputs = self.encoder(inputs_embeds=hidden_states, **kwargs)

        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = self.post_layernorm(last_hidden_state)

        pooled_output = last_hidden_state[:, 0, :]
        pooled_output = self.post_layernorm(pooled_output)

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
        )

    def get_input_embeddings(self):
        return self.embeddings


class Blip2QFormerMultiHeadAttention(nn.Cell):
    def __init__(self, config, is_cross_attention=False):
        super().__init__()
        self.config = config
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, "embedding_size"):
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention heads (%d)"
                % (config.hidden_size, config.num_attention_heads)
            )

        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.query = mint.nn.Linear(config.hidden_size, self.all_head_size)
        if is_cross_attention:
            self.key = mint.nn.Linear(config.encoder_hidden_size, self.all_head_size)
            self.value = mint.nn.Linear(config.encoder_hidden_size, self.all_head_size)
        else:
            self.key = mint.nn.Linear(config.hidden_size, self.all_head_size)
            self.value = mint.nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = mint.nn.Dropout(config.attention_probs_dropout_prob)
        self.save_attention = False

    def transpose_for_scores(self, x):
        new_x_shape = x.shape[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.reshape(*new_x_shape)
        return x.transpose(0, 2, 1, 3)

    def construct(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        **kwargs,
    ):
        is_cross_attention = encoder_hidden_states is not None

        if is_cross_attention:
            key_layer = self.transpose_for_scores(self.key(encoder_hidden_states))
            value_layer = self.transpose_for_scores(self.value(encoder_hidden_states))
            attn_mask = encoder_attention_mask
        else:
            key_layer = self.transpose_for_scores(self.key(hidden_states))
            value_layer = self.transpose_for_scores(self.value(hidden_states))
            attn_mask = attention_mask

        mixed_query_layer = self.query(hidden_states)
        query_layer = self.transpose_for_scores(mixed_query_layer)

        attention_scores = mint.matmul(query_layer, key_layer.transpose(0, 1, 3, 2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        if attn_mask is not None:
            attention_scores = attention_scores + attn_mask

        attention_probs = mint.softmax(attention_scores, dim=-1)

        attention_probs_dropped = self.dropout(attention_probs).astype(value_layer.dtype)

        context_layer = mint.matmul(attention_probs_dropped, value_layer)

        context_layer = context_layer.transpose(0, 2, 1, 3)
        new_context_layer_shape = context_layer.shape[:-2] + (self.all_head_size,)
        context_layer = context_layer.reshape(*new_context_layer_shape)

        return (context_layer, attention_probs)


# Copied from transformers.models.bert.modeling_bert.BertSelfOutput with Bert->Blip2QFormer
class Blip2QFormerSelfOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class Blip2QFormerAttention(nn.Cell):
    def __init__(self, config, is_cross_attention=False):
        super().__init__()
        self.attention = Blip2QFormerMultiHeadAttention(config, is_cross_attention)
        self.output = Blip2QFormerSelfOutput(config)

    def construct(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        **kwargs,
    ):
        attn_output, _ = self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            **kwargs,
        )
        attention_output = self.output(attn_output, hidden_states)
        return attention_output


# Copied from transformers.models.bert.modeling_bert.BertIntermediate with Bert->Blip2QFormer
class Blip2QFormerIntermediate(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        if isinstance(config.hidden_act, str):
            self.intermediate_act_fn = ACT2FN.get(config.hidden_act, ACT2FN.get("gelu"))
        else:
            self.intermediate_act_fn = config.hidden_act

    def construct(self, hidden_states):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.intermediate_act_fn(hidden_states)
        return hidden_states


# Copied from transformers.models.bert.modeling_bert.BertOutput with Bert->Blip2QFormer
class Blip2QFormerOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        return hidden_states


class Blip2QFormerLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = Blip2QFormerAttention(config)

        self.layer_idx = layer_idx

        if layer_idx % config.cross_attention_frequency == 0:
            self.crossattention = Blip2QFormerAttention(config, is_cross_attention=True)
            self.has_cross_attention = True
        else:
            self.has_cross_attention = False

        if config.use_qformer_text_input:
            self.intermediate = Blip2QFormerIntermediate(config)
            self.output = Blip2QFormerOutput(config)

        self.intermediate_query = Blip2QFormerIntermediate(config)
        self.output_query = Blip2QFormerOutput(config)

    def construct(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        query_length=0,
        **kwargs,
    ):
        attention_output = self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            **kwargs,
        )

        if query_length > 0:
            query_attention_output = attention_output[:, :query_length, :]

            if self.has_cross_attention:
                if encoder_hidden_states is None:
                    raise ValueError("encoder_hidden_states must be given for cross-attention layers")
                query_attention_output = self.crossattention(
                    hidden_states=query_attention_output,
                    attention_mask=attention_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    **kwargs,
                )

            layer_output = apply_chunking_to_forward(
                self.feed_forward_chunk_query,
                self.chunk_size_feed_forward,
                self.seq_len_dim,
                query_attention_output,
            )

            if attention_output.shape[1] > query_length:
                layer_output_text = apply_chunking_to_forward(
                    self.feed_forward_chunk,
                    self.chunk_size_feed_forward,
                    self.seq_len_dim,
                    attention_output[:, query_length:, :],
                )
                layer_output = mint.cat([layer_output, layer_output_text], dim=1)
        else:
            layer_output = apply_chunking_to_forward(
                self.feed_forward_chunk,
                self.chunk_size_feed_forward,
                self.seq_len_dim,
                attention_output,
            )
        return layer_output

    def feed_forward_chunk(self, attention_output):
        intermediate_output = self.intermediate(attention_output)
        layer_output = self.output(intermediate_output, attention_output)
        return layer_output

    def feed_forward_chunk_query(self, attention_output):
        intermediate_output = self.intermediate_query(attention_output)
        layer_output = self.output_query(intermediate_output, attention_output)
        return layer_output


class Blip2QFormerEncoder(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer = nn.CellList(
            [Blip2QFormerLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.gradient_checkpointing = False

    @can_return_tuple
    def construct(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        query_length=0,
        **kwargs,
    ):
        for i in range(self.config.num_hidden_layers):
            layer_module = self.layer[i]

            hidden_states = layer_module(
                hidden_states,
                attention_mask,
                encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                query_length=query_length,
                **kwargs,
            )

        return BaseModelOutputWithPastAndCrossAttentions(last_hidden_state=hidden_states)


class Blip2TextEmbeddings(nn.Cell):
    """Construct the embeddings from word and position embeddings."""

    def __init__(self, config):
        super().__init__()
        self.word_embeddings = mint.nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.position_embeddings = mint.nn.Embedding(config.max_position_embeddings, config.hidden_size)

        # position_ids: use Parameter instead of register_buffer
        self.position_ids = Parameter(
            mint.arange(config.max_position_embeddings).reshape(1, -1),
            requires_grad=False,
        )

    def construct(
        self,
        input_ids=None,
        position_ids=None,
        query_embeds=None,
    ):
        if input_ids is not None:
            seq_length = input_ids.shape[1]
        else:
            seq_length = 0

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        if input_ids is not None:
            embeddings = self.word_embeddings(input_ids)

            position_embeddings = self.position_embeddings(position_ids)
            embeddings = embeddings + position_embeddings

            if query_embeds is not None:
                if query_embeds.dtype != embeddings.dtype:
                    query_embeds = query_embeds.astype(embeddings.dtype)
                embeddings = mint.cat((query_embeds, embeddings), dim=1)
        else:
            embeddings = query_embeds

        return embeddings


@auto_docstring
class Blip2QFormerModel(Blip2PreTrainedModel):
    _supports_attention_backend = False
    _supports_flash_attn = False
    _supports_sdpa = False
    _supports_flex_attn = False

    def __init__(self, config: Blip2QFormerConfig):
        super().__init__(config)
        self.config = config

        self.layernorm = mint.nn.LayerNorm((config.hidden_size,), eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(config.hidden_dropout_prob)

        self.encoder = Blip2QFormerEncoder(config)

        self.post_init()

    def get_input_embeddings(self):
        return None

    def set_input_embeddings(self, value):
        raise NotImplementedError("Blip2QFormerModel does not own input embeddings and cannot set them.")

    def get_extended_attention_mask(self, attention_mask, input_shape, device=None, has_query: bool = False):
        if attention_mask.ndim == 3:
            extended_attention_mask = attention_mask.reshape(
                attention_mask.shape[0], 1, attention_mask.shape[1], attention_mask.shape[2]
            )
        elif attention_mask.ndim == 2:
            extended_attention_mask = attention_mask.reshape(
                attention_mask.shape[0], 1, 1, attention_mask.shape[1]
            )
        else:
            raise ValueError(
                f"Wrong shape for input_ids (shape {input_shape}) or attention_mask (shape {attention_mask.shape})"
            )
        extended_attention_mask = extended_attention_mask.astype(self.dtype)
        extended_attention_mask = (1.0 - extended_attention_mask) * -10000.0
        return extended_attention_mask

    @merge_with_config_defaults
    @capture_outputs
    def construct(
        self,
        query_embeds,
        query_length=None,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        **kwargs,
    ):
        query_length = (
            query_length if query_length is not None else (query_embeds.shape[1] if query_embeds is not None else 0)
        )

        query_embeds = query_embeds.astype(self.layernorm.weight.dtype)
        embedding_output = self.layernorm(query_embeds)
        embedding_output = self.dropout(embedding_output)

        input_shape = embedding_output.shape[:-1]
        batch_size, seq_length = input_shape

        if attention_mask is None:
            attention_mask = mint.ones((batch_size, seq_length))

        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape, None)

        if encoder_hidden_states is not None:
            if encoder_hidden_states.dtype != query_embeds.dtype:
                encoder_hidden_states = encoder_hidden_states.astype(query_embeds.dtype)

            if isinstance(encoder_hidden_states, list):
                encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states[0].shape
            else:
                encoder_batch_size, encoder_sequence_length, _ = encoder_hidden_states.shape
            encoder_hidden_shape = (encoder_batch_size, encoder_sequence_length)

            if isinstance(encoder_attention_mask, list):
                encoder_extended_attention_mask = [invert_attention_mask(mask, self.dtype) for mask in encoder_attention_mask]
            elif encoder_attention_mask is None:
                encoder_attention_mask = mint.ones(encoder_hidden_shape)
                encoder_extended_attention_mask = invert_attention_mask(encoder_attention_mask, self.dtype)
            else:
                encoder_extended_attention_mask = invert_attention_mask(encoder_attention_mask, self.dtype)
        else:
            encoder_extended_attention_mask = None

        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_extended_attention_mask,
            query_length=query_length,
            **kwargs,
        )
        sequence_output = encoder_outputs.last_hidden_state
        pooled_output = sequence_output[:, 0, :]

        return BaseModelOutputWithPoolingAndCrossAttentions(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
        )


@auto_docstring
class Blip2Model(Blip2PreTrainedModel):
    main_input_name = "pixel_values"

    def __init__(self, config: Blip2Config):
        super().__init__(config)

        self.vision_model = Blip2VisionModel._from_config(config.vision_config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.qformer = Blip2QFormerModel._from_config(config.qformer_config)
        self.language_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.text_config.hidden_size
        )
        if config.use_decoder_only_language_model:
            language_model = AutoModelForCausalLM.from_config(config.text_config)
        else:
            language_model = AutoModelForSeq2SeqLM.from_config(config.text_config)
        self.language_model = language_model

        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def get_encoder(self, modality=None):
        if modality is None:
            return self.language_model.get_encoder()
        return super().get_encoder(modality=modality)

    @can_return_tuple
    def get_text_features(
        self,
        input_ids,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        labels=None,
        **kwargs,
    ):
        if self.config.use_decoder_only_language_model:
            text_outputs = self.language_model.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                **kwargs,
            )
        else:
            text_outputs = self.language_model.get_encoder()(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                **kwargs,
            )
        return BaseModelOutputWithPooling(
            last_hidden_state=text_outputs.last_hidden_state,
            hidden_states=text_outputs.hidden_states,
            attentions=text_outputs.attentions,
        )

    @can_return_tuple
    def get_image_features(
        self,
        pixel_values,
        interpolate_pos_encoding=False,
        **kwargs,
    ):
        return self.vision_model(
            pixel_values=pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )

    @filter_out_non_signature_kwargs()
    def get_qformer_features(
        self,
        pixel_values,
        interpolate_pos_encoding=False,
    ):
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_dict=True,
        )
        image_embeds = vision_outputs.last_hidden_state
        batch_size = image_embeds.shape[0]
        image_attention_mask = mint.ones(image_embeds.shape[:-1], dtype=mindspore.int64)
        query_tokens = mint.broadcast_to(
            self.query_tokens,
            (batch_size, self.query_tokens.shape[1], self.query_tokens.shape[2]),
        )
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
            return_dict=True,
        )
        return query_outputs.last_hidden_state

    def get_placeholder_mask(self, input_ids, inputs_embeds):
        if input_ids is None:
            img_id_val = getattr(self.config, "image_token_index", getattr(self.config, "image_token_id", 0))
            img_id = mint.full((1,), img_id_val, dtype=mindspore.int64)
            special_image_mask = (
                inputs_embeds == self.get_input_embeddings()(img_id)
            )
            special_image_mask = special_image_mask.all(dim=-1)
        else:
            special_image_mask = input_ids == getattr(
                self.config, "image_token_index", getattr(self.config, "image_token_id", 0)
            )
        special_image_mask = special_image_mask.reshape(
            special_image_mask.shape + (1,)
        ).broadcast_to(inputs_embeds.shape)
        return special_image_mask

    @can_return_tuple
    def construct(
        self,
        pixel_values,
        input_ids,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        labels=None,
        interpolate_pos_encoding=False,
        **kwargs,
    ):
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )
        image_embeds = vision_outputs[0] if hasattr(vision_outputs, "__getitem__") else vision_outputs.last_hidden_state

        image_attention_mask = mint.ones(image_embeds.shape[:-1], dtype=mindspore.int64)
        query_tokens = mint.broadcast_to(
            self.query_tokens,
            (image_embeds.shape[0], self.query_tokens.shape[1], self.query_tokens.shape[2]),
        )
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
            **kwargs,
        )
        query_output = query_outputs[0] if hasattr(query_outputs, "__getitem__") else query_outputs.last_hidden_state

        if query_output.dtype != image_embeds.dtype:
            query_output = query_output.astype(image_embeds.dtype)

        language_model_inputs = self.language_projection(query_output)
        inputs_embeds = self.language_model.get_input_embeddings()(input_ids)

        if attention_mask is None:
            attention_mask = mint.ones_like(input_ids)

        language_model_inputs = language_model_inputs.astype(inputs_embeds.dtype)
        special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
        inputs_embeds = mint.where(special_image_mask, language_model_inputs, inputs_embeds)

        if self.config.use_decoder_only_language_model:
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **kwargs,
            )
            logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs.logits
            loss = None
            if labels is not None:
                labels = labels.astype(mindspore.int32)
                logits_slice = logits[:, -labels.shape[1] :, :]
                shift_logits = logits_slice[:, :-1, :].reshape(
                    -1, self.config.text_config.vocab_size
                )
                shift_labels = labels[:, 1:].reshape(-1)
                loss = mint.nn.functional.cross_entropy(shift_logits, shift_labels)
        else:
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                labels=labels,
                return_dict=True,
                **kwargs,
            )
            loss = outputs.loss
            logits = outputs.logits

        return Blip2ForConditionalGenerationModelOutput(
            loss=loss,
            logits=logits,
            vision_outputs=vision_outputs,
            qformer_outputs=query_outputs,
            language_model_outputs=outputs,
        )


@auto_docstring
class Blip2TextModelWithProjection(Blip2PreTrainedModel):
    def __init__(self, config: Blip2Config):
        super().__init__(config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.embeddings = Blip2TextEmbeddings(config.qformer_config)
        self.qformer = Blip2QFormerModel(config.qformer_config)
        self.text_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.image_text_hidden_size
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    @can_return_tuple
    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        **kwargs,
    ):
        query_embeds = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
        )
        text_outputs = self.qformer(
            query_embeds=query_embeds,
            query_length=0,
            attention_mask=attention_mask,
            **kwargs,
        )
        pooled_output = getattr(text_outputs, "pooler_output", None) or (
            text_outputs.last_hidden_state[:, 0, :] if text_outputs.last_hidden_state is not None else None
        )
        pooled_output = pooled_output.astype(self.text_projection.weight.dtype)
        text_embeds = self.text_projection(pooled_output)
        text_embeds = mint.nn.functional.normalize(text_embeds, dim=-1)
        return Blip2TextModelOutput(
            text_embeds=text_embeds,
            last_hidden_state=text_outputs.last_hidden_state,
            hidden_states=text_outputs.hidden_states,
            attentions=text_outputs.attentions,
        )


@auto_docstring
class Blip2VisionModelWithProjection(Blip2PreTrainedModel):
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config: Blip2Config):
        super().__init__(config)
        self.vision_model = Blip2VisionModel._from_config(config.vision_config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.qformer = Blip2QFormerModel._from_config(config.qformer_config)
        self.vision_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.image_text_hidden_size
        )
        self.post_init()

    def get_input_embeddings(self):
        return self.vision_model.embeddings.patch_embedding

    @can_return_tuple
    def construct(self, pixel_values=None, **kwargs):
        vision_outputs = self.vision_model(pixel_values=pixel_values, **kwargs)
        pooled_output = vision_outputs.pooler_output
        image_embeds = vision_outputs.last_hidden_state
        image_attention_mask = mint.ones(image_embeds.shape[:-1], dtype=mindspore.int64)
        query_tokens = mint.broadcast_to(
            self.query_tokens,
            (image_embeds.shape[0], self.query_tokens.shape[1], self.query_tokens.shape[2]),
        )
        query_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
            **kwargs,
        )
        embeds = query_outputs[0] if hasattr(query_outputs, "__getitem__") else query_outputs.last_hidden_state
        embeds = embeds.astype(self.vision_projection.weight.dtype)
        image_embeds = self.vision_projection(embeds)
        image_embeds = mint.nn.functional.normalize(image_embeds, dim=-1)
        return Blip2VisionModelOutput(
            image_embeds=image_embeds,
            last_hidden_state=vision_outputs.last_hidden_state,
            hidden_states=vision_outputs.hidden_states,
            attentions=vision_outputs.attentions,
        )


@auto_docstring
class Blip2ForConditionalGeneration(Blip2PreTrainedModel, GenerationMixin):
    main_input_name = "pixel_values"

    def __init__(self, config: Blip2Config):
        super().__init__(config)
        self.vision_model = Blip2VisionModel._from_config(config.vision_config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.qformer = Blip2QFormerModel._from_config(config.qformer_config)
        self.language_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.text_config.hidden_size
        )
        if config.use_decoder_only_language_model:
            language_model = AutoModelForCausalLM.from_config(config.text_config)
        else:
            language_model = AutoModelForSeq2SeqLM.from_config(config.text_config)
        self.language_model = language_model
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def get_encoder(self, modality=None):
        if modality is None:
            return self.language_model.get_encoder()
        return super().get_encoder(modality=modality)

    @can_return_tuple
    def get_image_features(
        self,
        pixel_values,
        interpolate_pos_encoding=False,
        **kwargs,
    ):
        kwargs_ = {k: v for k, v in kwargs.items() if k != "return_dict"}
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_dict=True,
            **kwargs_,
        )
        vision_outputs = BaseModelOutputWithVisionQformerOutputs(
            last_hidden_state=vision_outputs.last_hidden_state,
            pooler_output=vision_outputs.pooler_output,
            hidden_states=getattr(vision_outputs, "hidden_states", None),
            attentions=getattr(vision_outputs, "attentions", None),
            vision_outputs=vision_outputs,
            qformer_outputs=None,
        )
        image_embeds = vision_outputs.last_hidden_state
        image_attention_mask = mint.ones(image_embeds.shape[:-1], dtype=mindspore.int64)
        query_tokens = mint.broadcast_to(
            self.query_tokens,
            (image_embeds.shape[0], self.query_tokens.shape[1], self.query_tokens.shape[2]),
        )
        qformer_outputs = self.qformer(
            query_embeds=query_tokens,
            encoder_hidden_states=image_embeds,
            encoder_attention_mask=image_attention_mask,
            return_dict=True,
        )
        vision_outputs.qformer_outputs = qformer_outputs
        query_output = qformer_outputs.last_hidden_state
        if query_output.dtype != image_embeds.dtype:
            query_output = query_output.astype(image_embeds.dtype)
        image_features = self.language_projection(query_output)
        vision_outputs.pooler_output = image_features
        return vision_outputs

    def get_placeholder_mask(self, input_ids, inputs_embeds):
        if input_ids is None:
            img_id_val = getattr(self.config, "image_token_index", getattr(self.config, "image_token_id", 0))
            img_id = mint.full((1,), img_id_val, dtype=mindspore.int64)
            special_image_mask = inputs_embeds == self.get_input_embeddings()(img_id)
            # Reduce last dim only (axis=-1), keep (batch, seq); avoid .all() with no axis -> scalar bool
            special_image_mask = ops.ReduceAll(keep_dims=False)(special_image_mask, -1)
        else:
            special_image_mask = input_ids == getattr(
                self.config, "image_token_index", getattr(self.config, "image_token_id", 0)
            )
        # Ensure tensor for reshape/broadcast (avoid scalar bool from .all())
        if not hasattr(special_image_mask, "reshape"):
            special_image_mask = mint.full(inputs_embeds.shape[:-1] + (1,), float(special_image_mask))
            special_image_mask = special_image_mask.broadcast_to(inputs_embeds.shape)
        else:
            special_image_mask = special_image_mask.reshape(special_image_mask.shape + (1,)).broadcast_to(inputs_embeds.shape)
        return special_image_mask

    @can_return_tuple
    def construct(
        self,
        pixel_values,
        input_ids,
        attention_mask=None,
        decoder_input_ids=None,
        decoder_attention_mask=None,
        inputs_embeds=None,
        labels=None,
        interpolate_pos_encoding=False,
        **kwargs,
    ):
        image_features = self.get_image_features(
            pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
            return_dict=True,
        )
        language_model_inputs = image_features.pooler_output
        qformer_outputs = image_features.qformer_outputs
        vision_outputs = image_features.vision_outputs

        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        if attention_mask is None:
            attention_mask = mint.ones_like(input_ids)

        language_model_inputs = language_model_inputs.astype(inputs_embeds.dtype)
        img_token_id = getattr(self.config, "image_token_index", getattr(self.config, "image_token_id", None))
        if img_token_id is not None and input_ids is not None and (input_ids == img_token_id).any():
            special_image_mask = self.get_placeholder_mask(input_ids, inputs_embeds=inputs_embeds)
            inputs_embeds = mint.where(special_image_mask, language_model_inputs, inputs_embeds)
        else:
            # No image placeholder in sequence: prepend image features then text (BLIP-2 standard)
            query_ones = mint.ones((inputs_embeds.shape[0], language_model_inputs.shape[1]), dtype=attention_mask.dtype)
            attention_mask = mint.cat([query_ones, attention_mask], 1)
            inputs_embeds = mint.cat([language_model_inputs, inputs_embeds], 1)

        if self.config.use_decoder_only_language_model:
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                **kwargs,
            )
            logits = outputs[0] if isinstance(outputs, (tuple, list)) else outputs.logits
            loss = None
            if labels is not None:
                labels = labels.astype(mindspore.int32)
                logits_slice = logits[:, -labels.shape[1] :, :]
                shift_logits = logits_slice[:, :-1, :].reshape(
                    -1, self.config.text_config.vocab_size
                )
                shift_labels = labels[:, 1:].reshape(-1)
                loss = mint.nn.functional.cross_entropy(shift_logits, shift_labels)
        else:
            kwargs["return_dict"] = True
            outputs = self.language_model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                decoder_attention_mask=decoder_attention_mask,
                labels=labels,
                **kwargs,
            )
            loss = outputs.loss
            logits = outputs.logits

        return Blip2ForConditionalGenerationModelOutput(
            loss=loss,
            logits=logits,
            vision_outputs=vision_outputs,
            qformer_outputs=qformer_outputs,
            language_model_outputs=outputs,
        )


@auto_docstring
class Blip2ForImageTextRetrieval(Blip2PreTrainedModel):
    main_input_name = "pixel_values"
    input_modalities = ("image",)

    def __init__(self, config: Blip2Config):
        super().__init__(config)
        self.vision_model = Blip2VisionModel._from_config(config.vision_config)
        self.query_tokens = Parameter(
            mint.zeros((1, config.num_query_tokens, config.qformer_config.hidden_size))
        )
        self.embeddings = Blip2TextEmbeddings(config.qformer_config)
        self.qformer = Blip2QFormerModel._from_config(config.qformer_config)
        self.vision_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.image_text_hidden_size
        )
        self.text_projection = mint.nn.Linear(
            config.qformer_config.hidden_size, config.image_text_hidden_size
        )
        self.itm_head = mint.nn.Linear(config.qformer_config.hidden_size, 2)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.word_embeddings

    def set_input_embeddings(self, value):
        self.embeddings.word_embeddings = value

    def construct(
        self,
        pixel_values,
        input_ids,
        attention_mask=None,
        use_image_text_matching_head=False,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else getattr(
            self.config, "use_return_dict", True
        )
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        image_embeds = vision_outputs[0] if hasattr(vision_outputs, "__getitem__") else vision_outputs.last_hidden_state
        image_attention_mask = mint.ones(image_embeds.shape[:-1], dtype=mindspore.int64)

        if use_image_text_matching_head:
            query_tokens = mint.broadcast_to(
                self.query_tokens,
                (image_embeds.shape[0], self.query_tokens.shape[1], self.query_tokens.shape[2]),
            )
            if getattr(self.config, "image_token_index", None) is not None:
                input_ids = input_ids[:, self.config.num_query_tokens :]
            else:
                query_attention_mask = mint.ones(
                    query_tokens.shape[:-1], dtype=mindspore.int64
                )
                attention_mask = mint.cat([query_attention_mask, attention_mask], dim=1)
            query_embeds = self.embeddings(
                input_ids=input_ids,
                query_embeds=query_tokens,
            )
            text_outputs = self.qformer(
                query_embeds=query_embeds,
                query_length=query_tokens.shape[1],
                attention_mask=attention_mask,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
                return_dict=return_dict,
            )
            text_embeds = text_outputs[0] if not return_dict else text_outputs.last_hidden_state
            text_embeds = text_embeds.astype(self.itm_head.weight.dtype)
            output = self.itm_head(text_embeds[:, : query_tokens.shape[1], :])
            logits_per_image = output.mean(dim=1)
            logits_per_text = logits_per_image.T
        else:
            query_tokens = mint.broadcast_to(
                self.query_tokens,
                (image_embeds.shape[0], self.query_tokens.shape[1], self.query_tokens.shape[2]),
            )
            query_outputs = self.qformer(
                query_embeds=query_tokens,
                encoder_hidden_states=image_embeds,
                encoder_attention_mask=image_attention_mask,
                return_dict=return_dict,
            )
            image_embeds = query_outputs[0] if not return_dict else query_outputs.last_hidden_state
            image_embeds = image_embeds.astype(self.vision_projection.weight.dtype)

            if getattr(self.config, "image_token_index", None) is not None:
                input_ids = input_ids[:, self.config.num_query_tokens :]
                attention_mask = attention_mask[:, self.config.num_query_tokens :]

            query_embeds = self.embeddings(input_ids=input_ids)
            text_outputs = self.qformer(
                query_embeds=query_embeds,
                query_length=0,
                attention_mask=attention_mask,
                return_dict=return_dict,
            )
            question_embeds = text_outputs[0] if not return_dict else text_outputs.last_hidden_state
            question_embeds = question_embeds.astype(self.text_projection.weight.dtype)

            image_embeds = mint.nn.functional.normalize(
                self.vision_projection(image_embeds), dim=-1
            )
            text_embeds = mint.nn.functional.normalize(
                self.text_projection(question_embeds[:, 0, :]), dim=-1
            )
            logits_per_image = mint.matmul(image_embeds, text_embeds.T)
            logits_per_image, _ = logits_per_image.max(dim=1)
            logits_per_text = logits_per_image.T

        if not return_dict:
            return (
                logits_per_image,
                logits_per_text,
                text_embeds,
                image_embeds,
                text_outputs,
                vision_outputs,
            )
        return Blip2ImageTextMatchingModelOutput(
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )


__all__ = [
    "Blip2Model",
    "Blip2VisionModelWithProjection",
    "Blip2QFormerModel",
    "Blip2PreTrainedModel",
    "Blip2ForConditionalGeneration",
    "Blip2ForImageTextRetrieval",
    "Blip2VisionModel",
    "Blip2TextModelWithProjection",
]
