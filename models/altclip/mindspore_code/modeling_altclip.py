# Copyright 2022 The BAAI Teams Authors and The HuggingFace Inc. team. All rights reserved.
# AltCLIP MindSpore model.

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mindspore import nn, mint, Parameter
import mindspore

from .configuration_altclip import AltCLIPConfig, AltCLIPTextConfig, AltCLIPVisionConfig
from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutput,
    BaseModelOutputWithPooling,
    BaseModelOutputWithPoolingAndProjection,
    GradientCheckpointingLayer,
    ModelOutput,
    PreTrainedModel,
    TransformersKwargs,
    Unpack,
    apply_chunking_to_forward,
    auto_docstring,
    can_return_tuple,
    eager_attention_forward,
    init,
    logging,
    torch_int,
)

logger = logging.get_logger(__name__)


def contrastive_loss(logits):
    batch_size = logits.shape[0]
    labels = mint.arange(batch_size, dtype=mindspore.int32)
    return mint.nn.functional.cross_entropy(logits, labels)


def clip_loss(similarity):
    caption_loss = contrastive_loss(similarity)
    image_loss = contrastive_loss(similarity.transpose(0, 1))
    return (caption_loss + image_loss) / 2.0


@dataclass
@auto_docstring
class AltCLIPOutput(ModelOutput):
    loss: Any = None
    logits_per_image: Any = None
    logits_per_text: Any = None
    text_embeds: Any = None
    image_embeds: Any = None
    text_model_output: BaseModelOutputWithPooling = None
    vision_model_output: BaseModelOutputWithPooling = None

    def to_tuple(self) -> tuple:
        return tuple(
            self[k] if k not in ["text_model_output", "vision_model_output"] else getattr(self, k).to_tuple()
            for k in self.keys()
        )


class AltRobertaEmbeddings(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.word_embeddings = mint.nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.token_type_embeddings = mint.nn.Embedding(config.type_vocab_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(p=config.hidden_dropout_prob)
        self.position_ids = Parameter(
            mint.arange(config.max_position_embeddings).reshape(1, -1).astype(mindspore.int32),
            name="position_ids",
            requires_grad=False,
        )
        self.token_type_ids = Parameter(
            mint.zeros((1, config.max_position_embeddings), dtype=mindspore.int32),
            name="token_type_ids",
            requires_grad=False,
        )
        self.padding_idx = config.pad_token_id
        self.position_embeddings = mint.nn.Embedding(
            config.max_position_embeddings, config.hidden_size, padding_idx=self.padding_idx
        )

    def create_position_ids_from_input_ids(self, input_ids, padding_idx, past_key_values_length=0):
        mask = (input_ids != padding_idx).astype(mindspore.int32)
        incremental_indices = (mint.cumsum(mask, dim=1).astype(mask.dtype) + past_key_values_length) * mask
        return incremental_indices.astype(mindspore.int32) + padding_idx

    def create_position_ids_from_inputs_embeds(self, inputs_embeds, padding_idx):
        input_shape = inputs_embeds.shape[:-1]
        seq_len = input_shape[1]
        position_ids = mint.arange(
            padding_idx + 1, seq_len + padding_idx + 1, dtype=mindspore.int32
        )
        pos_1d = position_ids.reshape(1, -1)
        return mint.tile(pos_1d, (input_shape[0], 1))

    def construct(self, input_ids=None, token_type_ids=None, position_ids=None, inputs_embeds=None, past_key_values_length=0):
        if position_ids is None:
            if input_ids is not None:
                position_ids = self.create_position_ids_from_input_ids(
                    input_ids, self.padding_idx, past_key_values_length
                )
            else:
                position_ids = self.create_position_ids_from_inputs_embeds(inputs_embeds, self.padding_idx)

        if input_ids is not None:
            input_shape = input_ids.shape
        else:
            input_shape = inputs_embeds.shape[:-1]

        batch_size, seq_length = input_shape[0], input_shape[1]

        if token_type_ids is None:
            buffered = self.token_type_ids[:, :seq_length]
            token_type_ids = mint.tile(buffered, (batch_size, 1))

        if inputs_embeds is None:
            inputs_embeds = self.word_embeddings(input_ids)
        token_type_embeddings = self.token_type_embeddings(token_type_ids.astype(mindspore.int32))
        embeddings = inputs_embeds + token_type_embeddings
        position_embeddings = self.position_embeddings(position_ids.astype(mindspore.int32))
        embeddings = embeddings + position_embeddings
        embeddings = self.LayerNorm(embeddings)
        embeddings = self.dropout(embeddings)
        return embeddings


class AltRobertaSelfAttention(nn.Cell):
    def __init__(self, config):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(config, "embedding_size"):
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        self.num_attention_heads = config.num_attention_heads
        self.attention_head_size = config.hidden_size // config.num_attention_heads
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.key = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.value = mint.nn.Linear(config.hidden_size, self.all_head_size)
        self.dropout = mint.nn.Dropout(p=config.attention_probs_dropout_prob)

    def construct(self, hidden_states, attention_mask=None, output_attentions=False):
        batch, seq_len, _ = hidden_states.shape
        hidden_shape = (batch, seq_len, self.num_attention_heads, self.attention_head_size)

        query_layer = self.query(hidden_states).reshape(*hidden_shape).transpose(0, 2, 1, 3)
        key_layer = self.key(hidden_states).reshape(*hidden_shape).transpose(0, 2, 1, 3)
        value_layer = self.value(hidden_states).reshape(*hidden_shape).transpose(0, 2, 1, 3)

        attention_scores = mint.matmul(query_layer, key_layer.transpose(0, 1, 3, 2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask

        attention_probs = mint.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)

        context_layer = mint.matmul(attention_probs, value_layer)
        context_layer = context_layer.transpose(0, 2, 1, 3)
        context_layer = context_layer.reshape(batch, seq_len, self.all_head_size)

        outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)
        return outputs


ALT_ROBERTA_SELF_ATTENTION_CLASSES = {"eager": AltRobertaSelfAttention}


class AltRobertaSelfOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(p=config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class AltRobertaAttention(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.self = ALT_ROBERTA_SELF_ATTENTION_CLASSES[config._attn_implementation](config)
        self.output = AltRobertaSelfOutput(config)

    def construct(self, hidden_states, attention_mask=None, output_attentions=False):
        self_outputs = self.self(hidden_states, attention_mask=attention_mask, output_attentions=output_attentions)
        attention_output = self.output(self_outputs[0], hidden_states)
        return (attention_output,) + self_outputs[1:]


class AltRobertaIntermediate(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        self.intermediate_act_fn = ACT2FN[config.hidden_act] if isinstance(config.hidden_act, str) else config.hidden_act

    def construct(self, hidden_states):
        return self.intermediate_act_fn(self.dense(hidden_states))


class AltRobertaOutput(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.intermediate_size, config.hidden_size)
        self.LayerNorm = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)
        self.dropout = mint.nn.Dropout(p=config.hidden_dropout_prob)

    def construct(self, hidden_states, input_tensor):
        hidden_states = self.dense(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return self.LayerNorm(hidden_states + input_tensor)


class AltRobertaLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.seq_len_dim = 1
        self.attention = AltRobertaAttention(config)
        self.intermediate = AltRobertaIntermediate(config)
        self.output = AltRobertaOutput(config)

    def feed_forward_chunk(self, attention_output):
        return self.output(self.intermediate(attention_output), attention_output)

    def construct(self, hidden_states, attention_mask=None, output_attentions=False, **kwargs):
        self_attention_outputs = self.attention(
            hidden_states, attention_mask=attention_mask, output_attentions=output_attentions
        )
        attention_output = self_attention_outputs[0]
        outputs = self_attention_outputs[1:]
        layer_output = apply_chunking_to_forward(
            self.feed_forward_chunk, self.chunk_size_feed_forward, self.seq_len_dim, attention_output
        )
        return (layer_output,) + outputs


class AltRobertaEncoder(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layer = nn.CellList([AltRobertaLayer(config) for _ in range(config.num_hidden_layers)])

    def construct(self, hidden_states, attention_mask=None, output_attentions=False, output_hidden_states=False, return_dict=True, **kwargs):
        all_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None

        for layer_module in self.layer:
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            layer_outputs = layer_module(hidden_states, attention_mask, output_attentions, **kwargs)
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_self_attentions = all_self_attentions + (layer_outputs[1],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
        )


class AltRobertaPooler(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.dense = mint.nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = mint.nn.Tanh()

    def construct(self, hidden_states):
        first_token = hidden_states[:, 0]
        return self.activation(self.dense(first_token))


class AltCLIPAttention(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.embed_dim // self.num_heads
        self.scale = self.head_dim**-0.5
        self.dropout = config.attention_dropout
        self.k_proj = mint.nn.Linear(self.embed_dim, self.embed_dim)
        self.v_proj = mint.nn.Linear(self.embed_dim, self.embed_dim)
        self.q_proj = mint.nn.Linear(self.embed_dim, self.embed_dim)
        self.out_proj = mint.nn.Linear(self.embed_dim, self.embed_dim)

    def construct(self, hidden_states, attention_mask=None, output_attentions=False, **kwargs):
        batch_size, seq_length, embed_dim = hidden_states.shape
        queries = self.q_proj(hidden_states).reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys = self.k_proj(hidden_states).reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        values = self.v_proj(hidden_states).reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )
        attn_output, attn_weights = attention_interface(
            self, queries, keys, values, attention_mask,
            scaling=self.scale,
            dropout=0.0 if not self.training else self.dropout,
            **kwargs,
        )
        attn_output = attn_output.reshape(batch_size, seq_length, embed_dim)
        attn_output = self.out_proj(attn_output)
        if not output_attentions:
            attn_weights = None
        return attn_output, attn_weights


class AltCLIPMLP(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_fn = ACT2FN[config.hidden_act]
        self.fc1 = mint.nn.Linear(config.hidden_size, config.intermediate_size)
        self.fc2 = mint.nn.Linear(config.intermediate_size, config.hidden_size)

    def construct(self, hidden_states):
        return self.fc2(self.activation_fn(self.fc1(hidden_states)))


class AltCLIPEncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.embed_dim = config.hidden_size
        self.self_attn = AltCLIPAttention(config)
        self.layer_norm1 = mint.nn.LayerNorm([self.embed_dim], eps=config.layer_norm_eps)
        self.mlp = AltCLIPMLP(config)
        self.layer_norm2 = mint.nn.LayerNorm([self.embed_dim], eps=config.layer_norm_eps)

    def construct(self, hidden_states, attention_mask, output_attentions=False, **kwargs):
        residual = hidden_states
        hidden_states, attn_weights = self.self_attn(
            self.layer_norm1(hidden_states),
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            **kwargs,
        )
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = residual + self.mlp(self.layer_norm2(hidden_states))
        return (hidden_states,) + ((attn_weights,) if output_attentions else ())


class AltCLIPEncoder(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.layers = nn.CellList([AltCLIPEncoderLayer(config) for _ in range(config.num_hidden_layers)])

    def construct(self, inputs_embeds, attention_mask=None, output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states

        encoder_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        hidden_states = inputs_embeds

        for encoder_layer in self.layers:
            if output_hidden_states:
                encoder_states = encoder_states + (hidden_states,)
            layer_outputs = encoder_layer(hidden_states, attention_mask, output_attentions=output_attentions, **kwargs)
            hidden_states = layer_outputs[0]
            if output_attentions:
                all_attentions = all_attentions + (layer_outputs[1],)

        if output_hidden_states:
            encoder_states = encoder_states + (hidden_states,)
        return BaseModelOutput(
            last_hidden_state=hidden_states, hidden_states=encoder_states, attentions=all_attentions
        )


class AltCLIPVisionEmbeddings(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_dim = config.hidden_size
        self.image_size = config.image_size
        self.patch_size = config.patch_size
        self.class_embedding = Parameter(mint.randn(self.embed_dim), name="class_embedding")
        self.patch_embedding = mint.nn.Conv2d(
            config.num_channels, self.embed_dim,
            kernel_size=self.patch_size, stride=self.patch_size, bias=False,
        )
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.num_positions = self.num_patches + 1
        self.position_embedding = mint.nn.Embedding(self.num_positions, self.embed_dim)
        self.position_ids = Parameter(
            mint.arange(self.num_positions).reshape(1, -1).astype(mindspore.int32),
            name="position_ids",
            requires_grad=False,
        )

    def interpolate_pos_encoding(self, embeddings, height, width):
        num_patches = embeddings.shape[1] - 1
        emb_t = getattr(self.position_embedding, "embedding_table", getattr(self.position_embedding, "weight", None))
        position_embedding = emb_t.reshape(1, -1, self.embed_dim)
        num_positions = position_embedding.shape[1] - 1

        class_pos_embed = position_embedding[:, :1]
        patch_pos_embed = position_embedding[:, 1:]
        dim = embeddings.shape[-1]
        new_height = height // self.patch_size
        new_width = width // self.patch_size

        sqrt_n = torch_int(num_positions**0.5)
        patch_pos_embed = patch_pos_embed.reshape(1, sqrt_n, sqrt_n, dim).transpose(0, 3, 1, 2)
        patch_pos_embed = mint.nn.functional.interpolate(
            patch_pos_embed, size=(new_height, new_width), mode="bicubic", align_corners=False
        )
        patch_pos_embed = patch_pos_embed.transpose(0, 2, 3, 1).reshape(1, -1, dim)
        return mint.cat([class_pos_embed, patch_pos_embed], dim=1)

    def construct(self, pixel_values, interpolate_pos_encoding=False):
        batch_size, _, height, width = pixel_values.shape
        if not interpolate_pos_encoding and (height != self.image_size or width != self.image_size):
            raise ValueError(f"Input image size ({height}*{width}) doesn't match model ({self.image_size}*{self.image_size}).")
        target_dtype = self.patch_embedding.weight.dtype
        patch_embeds = self.patch_embedding(pixel_values.astype(target_dtype))
        patch_embeds = patch_embeds.reshape(
            batch_size, self.embed_dim, -1
        ).transpose(0, 2, 1)
        class_embeds = self.class_embedding.reshape(1, 1, -1).broadcast_to((batch_size, 1, self.embed_dim))
        embeddings = mint.cat([class_embeds, patch_embeds], dim=1)
        if interpolate_pos_encoding:
            embeddings = embeddings + self.interpolate_pos_encoding(embeddings, height, width)
        else:
            pos_emb = self.position_embedding(self.position_ids.astype(mindspore.int32))
            embeddings = embeddings + pos_emb
        return embeddings


@auto_docstring
class AltCLIPPreTrainedModel(PreTrainedModel):
    config_class = AltCLIPConfig
    base_model_prefix = "altclip"

    def _init_weights(self, module):
        factor = getattr(self.config, "initializer_factor", 1.0)
        if hasattr(self.config, "vision_config"):
            factor = getattr(self.config, "initializer_factor", 1.0)
        if isinstance(module, AltCLIPVisionEmbeddings):
            init.normal_(module.class_embedding, mean=0.0, std=module.embed_dim**-0.5 * factor)
            init.normal_(module.patch_embedding.weight, std=module.config.initializer_range * factor)
            emb_table = getattr(module.position_embedding, "embedding_table", getattr(module.position_embedding, "weight", None))
            if emb_table is not None:
                init.normal_(emb_table, std=module.config.initializer_range * factor)
            init.copy_(module.position_ids, mint.arange(module.num_positions).reshape(1, -1))
        elif isinstance(module, AltCLIPAttention):
            in_proj_std = (module.embed_dim**-0.5) * ((2 * module.config.num_hidden_layers) ** -0.5) * factor
            out_proj_std = (module.embed_dim**-0.5) * factor
            init.normal_(module.q_proj.weight, std=in_proj_std)
            init.normal_(module.k_proj.weight, std=in_proj_std)
            init.normal_(module.v_proj.weight, std=in_proj_std)
            init.normal_(module.out_proj.weight, std=out_proj_std)
        elif isinstance(module, AltCLIPMLP):
            in_proj_std = (module.config.hidden_size**-0.5) * ((2 * module.config.num_hidden_layers) ** -0.5) * factor
            fc_std = (2 * module.config.hidden_size) ** -0.5 * factor
            init.normal_(module.fc1.weight, std=fc_std)
            init.normal_(module.fc2.weight, std=in_proj_std)
        elif isinstance(module, mint.nn.LayerNorm):
            if hasattr(module, "bias") and module.bias is not None:
                init.zeros_(module.bias)
            init.ones_(module.weight)
        elif isinstance(module, mint.nn.Linear):
            init.normal_(module.weight, mean=0.0, std=factor)
            if hasattr(module, "bias") and module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, mint.nn.Embedding):
            emb = getattr(module, "embedding_table", getattr(module, "weight", None))
            if emb is not None:
                init.normal_(emb, mean=0.0, std=factor)
            if hasattr(module, "padding_idx") and module.padding_idx is not None:
                pass  # skip explicit padding zero for MindSpore
        elif isinstance(module, AltRobertaEmbeddings):
            init.copy_(module.position_ids, mint.arange(module.position_ids.shape[-1]).reshape(1, -1))
            init.zeros_(module.token_type_ids)


class AltCLIPVisionTransformer(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        embed_dim = config.hidden_size
        self.embeddings = AltCLIPVisionEmbeddings(config)
        self.pre_layrnorm = mint.nn.LayerNorm([embed_dim], eps=config.layer_norm_eps)
        self.encoder = AltCLIPEncoder(config)
        self.post_layernorm = mint.nn.LayerNorm([embed_dim], eps=config.layer_norm_eps)

    def construct(
        self,
        pixel_values=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        interpolate_pos_encoding=False,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states

        if pixel_values is None:
            raise ValueError("You have to specify pixel_values")

        hidden_states = self.embeddings(pixel_values, interpolate_pos_encoding=interpolate_pos_encoding)
        hidden_states = self.pre_layrnorm(hidden_states)
        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        last_hidden_state = encoder_outputs.last_hidden_state
        pooled_output = self.post_layernorm(last_hidden_state[:, 0, :])
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class AltCLIPVisionModel(AltCLIPPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.vision_model = AltCLIPVisionTransformer(config)
        self.post_init()

    def construct(
        self,
        pixel_values=None,
        output_attentions=None,
        output_hidden_states=None,
        interpolate_pos_encoding=False,
        return_dict=None,
        **kwargs,
    ):
        return self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )


class AltRobertaModel(AltCLIPPreTrainedModel):
    def __init__(self, config, add_pooling_layer=True):
        super().__init__(config)
        self.config = config
        self.embeddings = AltRobertaEmbeddings(config)
        self.encoder = AltRobertaEncoder(config)
        self.pooler = AltRobertaPooler(config) if add_pooling_layer else None
        self.post_init()

    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        **kwargs,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both input_ids and inputs_embeds")
        if input_ids is not None:
            input_shape = input_ids.shape
        elif inputs_embeds is not None:
            input_shape = inputs_embeds.shape[:-1]
        else:
            raise ValueError("You have to specify either input_ids or inputs_embeds")

        batch_size, seq_length = input_shape[0], input_shape[1]

        if attention_mask is None:
            attention_mask = mint.ones((batch_size, seq_length))

        if token_type_ids is None:
            token_type_ids = self.embeddings.token_type_ids[:, :seq_length]
            token_type_ids = mint.tile(token_type_ids, (batch_size, 1))

        extended_attention_mask = self.get_extended_attention_mask(attention_mask, input_shape)

        embedding_output = self.embeddings(
            input_ids=input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask=extended_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        sequence_output = encoder_outputs.last_hidden_state
        pooled_output = self.pooler(sequence_output) if self.pooler is not None else None
        return BaseModelOutputWithPooling(
            last_hidden_state=sequence_output,
            pooler_output=pooled_output,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


class AltCLIPTextModel(AltCLIPPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.roberta = AltRobertaModel(config, add_pooling_layer=False)
        self.transformation = mint.nn.Linear(config.hidden_size, config.project_dim)
        self.pre_LN = mint.nn.LayerNorm([config.hidden_size], eps=config.layer_norm_eps)
        self.post_init()

    @can_return_tuple
    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        position_ids=None,
        inputs_embeds=None,
        output_attentions=None,
        return_dict=None,
        output_hidden_states=None,
        **kwargs,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            inputs_embeds=inputs_embeds,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        sequence_output = self.pre_LN(outputs.last_hidden_state)
        projection_state = self.transformation(sequence_output)
        pooler_output = projection_state[:, 0]

        return BaseModelOutputWithPoolingAndProjection(
            last_hidden_state=projection_state,
            pooler_output=pooler_output,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class AltCLIPModel(AltCLIPPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)

        if not isinstance(config.vision_config, AltCLIPVisionConfig):
            raise TypeError(f"config.vision_config expected AltCLIPVisionConfig, got {type(config.vision_config)}")
        if not isinstance(config.text_config, AltCLIPTextConfig):
            raise TypeError(f"config.text_config expected AltCLIPTextConfig, got {type(config.text_config)}")

        text_config = config.text_config
        vision_config = config.vision_config
        vision_config._attn_implementation = config._attn_implementation

        self.projection_dim = config.projection_dim
        self.text_embed_dim = text_config.project_dim
        self.vision_embed_dim = vision_config.hidden_size

        self.text_model = AltCLIPTextModel(text_config)
        self.vision_model = AltCLIPVisionTransformer(vision_config)
        self.visual_projection = mint.nn.Linear(self.vision_embed_dim, self.projection_dim, bias=False)
        self.text_projection = mint.nn.Linear(self.text_embed_dim, self.projection_dim, bias=False)
        self.logit_scale = Parameter(
            mindspore.Tensor(float(config.logit_scale_init_value), mindspore.float32),
            name="logit_scale",
        )
        self.post_init()

    @can_return_tuple
    def get_text_features(self, input_ids, attention_mask=None, position_ids=None, token_type_ids=None, **kwargs):
        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            return_dict=True,
            **kwargs,
        )
        text_outputs.pooler_output = self.text_projection(text_outputs.pooler_output)
        return text_outputs

    @can_return_tuple
    def get_image_features(self, pixel_values, interpolate_pos_encoding=False, **kwargs):
        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            interpolate_pos_encoding=interpolate_pos_encoding,
            **kwargs,
        )
        vision_outputs.pooler_output = self.visual_projection(vision_outputs.pooler_output)
        return vision_outputs

    def construct(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        position_ids=None,
        token_type_ids=None,
        return_loss=None,
        output_attentions=None,
        output_hidden_states=None,
        interpolate_pos_encoding=False,
        return_dict=None,
        **kwargs,
    ):
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states

        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            position_ids=position_ids,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )

        vision_outputs = self.vision_model(
            pixel_values=pixel_values,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            interpolate_pos_encoding=interpolate_pos_encoding,
        )

        image_embeds = self.visual_projection(vision_outputs.pooler_output)
        text_embeds = self.text_projection(text_outputs.pooler_output)

        eps = float(1e-12)
        img_norm = mint.sqrt(mint.sum(image_embeds * image_embeds, dim=-1, keepdim=True) + eps)
        txt_norm = mint.sqrt(mint.sum(text_embeds * text_embeds, dim=-1, keepdim=True) + eps)
        image_embeds = image_embeds / img_norm
        text_embeds = text_embeds / txt_norm

        logit_scale = mint.exp(self.logit_scale)
        logits_per_text = mint.matmul(text_embeds, image_embeds.transpose(0, 1)) * logit_scale
        logits_per_image = logits_per_text.transpose(0, 1)

        loss = None
        if return_loss:
            loss = clip_loss(logits_per_text)

        if not return_dict:
            return (loss, logits_per_image, logits_per_text, text_embeds, image_embeds, text_outputs, vision_outputs)

        return AltCLIPOutput(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )


__all__ = ["AltCLIPPreTrainedModel", "AltCLIPVisionModel", "AltCLIPTextModel", "AltCLIPModel"]
