# Copyright 2025 Apple Inc. and The HuggingFace Team. All rights reserved.
# Aimv2 MindSpore model.

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from mindspore import nn, mint, Parameter
import mindspore

from .configuration_aimv2 import Aimv2Config, Aimv2TextConfig, Aimv2VisionConfig
from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    BaseModelOutput,
    BaseModelOutputWithPooling,
    GradientCheckpointingLayer,
    ModelOutput,
    PreTrainedModel,
    auto_docstring,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    eager_attention_forward,
    init,
    merge_with_config_defaults,
    use_kernel_forward_from_hub,
)


@dataclass
@auto_docstring
class Aimv2Output(ModelOutput):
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


@use_kernel_forward_from_hub("RMSNorm")
class Aimv2RMSNorm(nn.Cell):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = Parameter(mint.ones(hidden_size), name="weight")
        self.variance_epsilon = eps

    def construct(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(mindspore.float32)
        variance = hidden_states.pow(2).mean(-1, keep_dims=True)
        hidden_states = hidden_states * mint.pow(variance + self.variance_epsilon, -0.5)
        return (self.weight * hidden_states.astype(input_dtype))

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Aimv2MLP(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = mint.nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class Aimv2VisionEmbeddings(nn.Cell):
    def __init__(self, config: Aimv2VisionConfig):
        super().__init__()
        self.config = config
        self.patch_size = config.patch_size
        self.patch_embed = mint.nn.Conv2d(
            config.num_channels, config.hidden_size, kernel_size=config.patch_size, stride=config.patch_size
        )
        self.rms_norm = Aimv2RMSNorm(config.hidden_size, config.rms_norm_eps)

        num_patches = (config.image_size // config.patch_size) ** 2
        if not self.config.is_native:
            self.position_embedding = mint.nn.Embedding(num_patches, config.hidden_size)
        self.position_ids = Parameter(
            mint.arange(num_patches).reshape(1, -1).astype(mindspore.int32),
            name="position_ids",
            requires_grad=False,
        )

    @staticmethod
    def build_2d_sincos_position_embedding(height, width, embed_dim=256, temperature=10000.0, dtype=mindspore.float32):
        grid_w = mint.arange(int(width), dtype=dtype)
        grid_h = mint.arange(int(height), dtype=dtype)
        grid_h, grid_w = mint.meshgrid(grid_w, grid_h, indexing="xy")

        pos_dim = embed_dim // 4
        omega = mint.arange(pos_dim, dtype=dtype) / pos_dim
        omega = 1.0 / (temperature**omega)

        out_h = mint.matmul(grid_h.flatten().reshape(-1, 1), omega.reshape(1, -1))
        out_w = mint.matmul(grid_w.flatten().reshape(-1, 1), omega.reshape(1, -1))

        out = mint.cat([out_h.sin(), out_h.cos(), out_w.sin(), out_w.cos()], axis=1)
        return out.reshape(1, -1, embed_dim)

    def construct(self, pixel_values):
        _, _, height, width = pixel_values.shape
        hidden_states = self.patch_embed(pixel_values)
        B, C = hidden_states.shape[0], hidden_states.shape[1]
        hidden_states = hidden_states.reshape(B, C, -1).transpose(0, 2, 1)
        hidden_states = self.rms_norm(hidden_states)

        if self.config.is_native:
            pos_embed = self.build_2d_sincos_position_embedding(
                height // self.patch_size,
                width // self.patch_size,
                embed_dim=self.config.hidden_size,
                dtype=hidden_states.dtype,
            )
        else:
            pos_embed = self.position_embedding(self.position_ids.astype(mindspore.int32))

        hidden_states = hidden_states + pos_embed
        return hidden_states


class Aimv2TextEmbeddings(nn.Cell):
    def __init__(self, config: Aimv2TextConfig):
        super().__init__()
        embed_dim = config.hidden_size
        self.token_embedding = mint.nn.Embedding(config.vocab_size, embed_dim)
        self.position_embedding = mint.nn.Embedding(config.max_position_embeddings, embed_dim)
        self.position_ids = Parameter(
            mint.arange(config.max_position_embeddings).reshape(1, -1).astype(mindspore.int32),
            name="position_ids",
            requires_grad=False,
        )

    def construct(self, input_ids=None, position_ids=None, inputs_embeds=None):
        seq_length = input_ids.shape[-1] if input_ids is not None else inputs_embeds.shape[-2]
        emb_w = getattr(self.position_embedding, "weight", getattr(self.position_embedding, "embedding_table", None))
        max_position_embedding = emb_w.shape[0]

        if seq_length > max_position_embedding:
            raise ValueError(
                f"Sequence length must be less than max_position_embeddings (got `sequence length`: "
                f"{seq_length} and max_position_embeddings: {max_position_embedding}"
            )

        if position_ids is None:
            position_ids = self.position_ids[:, :seq_length]

        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)

        position_embeddings = self.position_embedding(position_ids.astype(mindspore.int32))
        embeddings = inputs_embeds + position_embeddings
        return embeddings


def _eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights.astype(mindspore.float32), dim=-1).astype(query.dtype)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = mint.matmul(attn_weights, value)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


class Aimv2Attention(nn.Cell):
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
        self.dropout = config.attention_dropout
        self.is_causal = False
        self.k_proj = mint.nn.Linear(self.embed_dim, self.embed_dim, bias=config.qkv_bias)
        self.v_proj = mint.nn.Linear(self.embed_dim, self.embed_dim, bias=config.qkv_bias)
        self.q_proj = mint.nn.Linear(self.embed_dim, self.embed_dim, bias=config.qkv_bias)
        self.out_proj = mint.nn.Linear(self.embed_dim, self.embed_dim, bias=config.qkv_bias)

    def construct(self, hidden_states, attention_mask=None, **kwargs):
        batch_size, seq_length, embed_dim = hidden_states.shape

        queries = self.q_proj(hidden_states)
        keys = self.k_proj(hidden_states)
        values = self.v_proj(hidden_states)

        queries = queries.reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        keys = keys.reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        values = values.reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            getattr(self.config, "_attn_implementation", "eager"), _eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            queries,
            keys,
            values,
            attention_mask,
            scaling=self.scale,
            dropout=0.0 if not self.training else self.dropout,
        )

        attn_output = attn_output.reshape(batch_size, seq_length, embed_dim)
        attn_output = self.out_proj(attn_output)
        return attn_output, attn_weights


class Aimv2EncoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Aimv2VisionConfig):
        super().__init__()
        self.attention = Aimv2Attention(config)
        self.ffn = Aimv2MLP(config)
        self.rms_norm1 = Aimv2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rms_norm2 = Aimv2RMSNorm(config.hidden_size, config.rms_norm_eps)

    def construct(self, hidden_states, attention_mask=None, **kwargs):
        norm_hidden_states = self.rms_norm1(hidden_states)
        attn_output, _ = self.attention(hidden_states=norm_hidden_states, attention_mask=attention_mask, **kwargs)
        hidden_states = hidden_states + attn_output
        norm_hidden_states = self.rms_norm2(hidden_states)
        mlp_output = self.ffn(norm_hidden_states)
        hidden_states = hidden_states + mlp_output
        return hidden_states


class Aimv2Encoder(nn.Cell):
    def __init__(self, config: Aimv2Config):
        super().__init__()
        self.config = config
        self.layers = nn.CellList([Aimv2EncoderLayer(config) for _ in range(config.num_hidden_layers)])

    @auto_docstring
    def construct(self, inputs_embeds, attention_mask=None, **kwargs):
        hidden_states = inputs_embeds
        for encoder_layer in self.layers:
            hidden_states = encoder_layer(hidden_states, attention_mask, **kwargs)
        return BaseModelOutput(last_hidden_state=hidden_states)


class Aimv2AttentionPoolingHead(nn.Cell):
    def __init__(self, config: Aimv2VisionConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.k_proj = mint.nn.Linear(self.hidden_size, self.hidden_size, bias=config.qkv_bias)
        self.v_proj = mint.nn.Linear(self.hidden_size, self.hidden_size, bias=config.qkv_bias)
        self.cls_token = Parameter(mint.zeros((1, 1, self.hidden_size)), name="cls_token")
        self.output_proj = mint.nn.Linear(self.hidden_size, self.hidden_size, bias=True)

    def construct(self, hidden_states):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        cls_token = self.cls_token.broadcast_to((batch_size, 1, self.hidden_size))

        key = self.k_proj(hidden_states).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        value = self.v_proj(hidden_states).reshape(batch_size, seq_len, self.num_heads, self.head_dim)
        query = cls_token.reshape(batch_size, 1, self.num_heads, self.head_dim)

        key = key.transpose(0, 2, 1, 3)
        value = value.transpose(0, 2, 1, 3)
        query = query.transpose(0, 2, 1, 3)

        scaling = self.head_dim**-0.5
        attn_output, _ = eager_attention_forward(
            self, query, key, value, attention_mask=None, scaling=scaling, dropout=0.0
        )
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch_size, 1, hidden_dim)
        attn_output = attn_output.mean(axis=1)
        output = self.output_proj(attn_output)
        return output


@auto_docstring
class Aimv2PreTrainedModel(PreTrainedModel):
    config_class = Aimv2Config

    def _init_weights(self, module):
        cfg = getattr(self.config, "vision_config", None) or getattr(self.config, "text_config", self.config)
        std = getattr(cfg, "initializer_range", 0.02)
        if isinstance(module, (mint.nn.Linear, mint.nn.Conv2d)):
            init.normal_(module.weight, mean=0.0, std=std)
            if hasattr(module, "bias") and module.bias is not None:
                init.zeros_(module.bias)
        elif isinstance(module, mint.nn.Embedding):
            w = getattr(module, "weight", getattr(module, "embedding_table", None))
            if w is not None:
                init.normal_(w, mean=0.0, std=std)
        if hasattr(module, "logit_scale"):
            if isinstance(module.logit_scale, Parameter):
                init.constant_(module.logit_scale, math.log(1 / 0.07))
        elif isinstance(module, Aimv2AttentionPoolingHead):
            cfg = getattr(self.config, "vision_config", self.config)
            init.normal_(module.cls_token, mean=0.0, std=getattr(cfg, "initializer_range", 0.02))
        elif isinstance(module, Aimv2RMSNorm):
            init.ones_(module.weight)
        elif isinstance(module, Aimv2VisionEmbeddings):
            if hasattr(module, "position_ids"):
                init.copy_(module.position_ids, mint.arange(module.position_ids.shape[-1]).reshape(1, -1))
        elif isinstance(module, Aimv2TextEmbeddings):
            if hasattr(module, "position_ids"):
                init.copy_(module.position_ids, mint.arange(module.position_ids.shape[-1]).reshape(1, -1))


@auto_docstring
class Aimv2VisionModel(Aimv2PreTrainedModel):
    config_class = Aimv2VisionConfig

    def __init__(self, config: Aimv2VisionConfig):
        super().__init__(config)
        self.config = config
        self.embeddings = Aimv2VisionEmbeddings(config)
        self.encoder = Aimv2Encoder(config)
        self.rms_norm = Aimv2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.use_head = config.use_head
        if self.use_head:
            self.head = Aimv2AttentionPoolingHead(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.patch_embed

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def construct(self, pixel_values, **kwargs):
        hidden_states = self.embeddings(pixel_values)
        encoder_outputs: BaseModelOutput = self.encoder(inputs_embeds=hidden_states, **kwargs)
        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = self.rms_norm(last_hidden_state)
        pooler_output = self.head(last_hidden_state) if self.use_head else None
        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
        )


@auto_docstring
class Aimv2TextModel(Aimv2PreTrainedModel):
    config_class = Aimv2TextConfig

    def __init__(self, config: Aimv2TextConfig):
        super().__init__(config)
        self.config = config
        self.embeddings = Aimv2TextEmbeddings(config)
        self.encoder = Aimv2Encoder(config)
        self.rms_norm = Aimv2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.eos_token_id = config.eos_token_id
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings.token_embedding

    def set_input_embeddings(self, value):
        self.embeddings.token_embedding = value

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    @auto_docstring
    def construct(self, input_ids, attention_mask=None, **kwargs):
        hidden_states = self.embeddings(input_ids)
        batch_size, seq_len, _ = hidden_states.shape

        cache_position = mint.arange(seq_len, dtype=mindspore.int32)
        position_ids = cache_position.reshape(1, -1).broadcast_to((batch_size, -1))
        if attention_mask is not None:
            attention_mask = create_causal_mask(
                config=self.config,
                inputs_embeds=hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=None,
            )

        encoder_outputs = self.encoder(
            inputs_embeds=hidden_states,
            attention_mask=attention_mask,
            **kwargs,
        )

        last_hidden_state = encoder_outputs.last_hidden_state
        last_hidden_state = self.rms_norm(last_hidden_state)

        eos_pos = (input_ids.astype(mindspore.int32) == self.eos_token_id).astype(mindspore.int32)
        eos_pos = mint.argmax(eos_pos, dim=-1)
        batch_idx = mint.arange(batch_size, dtype=mindspore.int32)
        pooled_output = last_hidden_state[batch_idx, eos_pos]

        return BaseModelOutputWithPooling(
            last_hidden_state=last_hidden_state,
            pooler_output=pooled_output,
        )


def _get_vector_norm(tensor):
    square_tensor = mint.pow(tensor, 2)
    sum_tensor = mint.sum(square_tensor, dim=-1, keepdim=True)
    return mint.pow(sum_tensor, 0.5)


@auto_docstring
class Aimv2Model(Aimv2PreTrainedModel):
    config_class = Aimv2Config

    def __init__(self, config: Aimv2Config):
        super().__init__(config)
        self.projection_dim = config.projection_dim
        self.vision_embed_dim = config.vision_config.hidden_size
        self.text_embed_dim = config.text_config.hidden_size

        self.vision_model = Aimv2VisionModel._from_config(config.vision_config)
        self.text_model = Aimv2TextModel._from_config(config.text_config)

        self.visual_projection = mint.nn.Linear(self.vision_embed_dim, self.projection_dim, bias=False)
        self.text_projection = mint.nn.Linear(self.text_embed_dim, self.projection_dim, bias=False)

        self.logit_scale = Parameter(
            mindspore.Tensor(self.config.logit_scale_init_value, mindspore.float32),
            name="logit_scale",
        )
        self.max_log_logit_scale = math.log(config.max_logit_scale)

        self.post_init()

    @can_return_tuple
    @auto_docstring
    def get_text_features(
        self,
        input_ids,
        attention_mask=None,
        position_ids=None,
        **kwargs,
    ):
        text_outputs: BaseModelOutputWithPooling = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            **kwargs,
        )
        pooled_output = text_outputs.pooler_output
        text_outputs.pooler_output = self.text_projection(pooled_output)
        return text_outputs

    @can_return_tuple
    @auto_docstring
    def get_image_features(
        self,
        pixel_values,
        interpolate_pos_encoding: bool = False,
        **kwargs,
    ):
        vision_outputs: BaseModelOutputWithPooling = self.vision_model(
            pixel_values=pixel_values,
            **kwargs,
        )
        pooled_output = vision_outputs.pooler_output
        vision_outputs.pooler_output = self.visual_projection(pooled_output)
        return vision_outputs

    @auto_docstring
    @can_return_tuple
    def construct(
        self,
        input_ids=None,
        pixel_values=None,
        attention_mask=None,
        **kwargs,
    ):
        vision_outputs: BaseModelOutputWithPooling = self.vision_model(pixel_values=pixel_values, **kwargs)
        text_outputs: BaseModelOutputWithPooling = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            **kwargs,
        )

        image_embeds = vision_outputs.pooler_output
        image_embeds = self.visual_projection(image_embeds)

        text_embeds = text_outputs.pooler_output
        text_embeds = self.text_projection(text_embeds)

        image_embeds = image_embeds / _get_vector_norm(image_embeds)
        text_embeds = text_embeds / _get_vector_norm(text_embeds)

        logit_scale = mint.clamp(self.logit_scale, 0.0, self.max_log_logit_scale)
        logit_scale = mint.exp(logit_scale)
        logits_per_text = mint.matmul(
            (logit_scale * text_embeds),
            image_embeds.transpose(0, 1),
        )
        logits_per_image = logits_per_text.transpose(0, 1)

        return Aimv2Output(
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_outputs,
            vision_model_output=vision_outputs,
        )


__all__ = ["Aimv2VisionModel", "Aimv2Model", "Aimv2PreTrainedModel", "Aimv2TextModel"]
