# Copyright 2025 HuggingFace Inc. and the Swiss AI Initiative. All rights reserved.
# MindSpore Apertus model

from __future__ import annotations

from collections.abc import Callable
from typing import Optional

import mindspore
from mindspore import nn, mint
from mindspore import Parameter

from .utils import (
    ACT2CLS,
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    Cache,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    PreTrainedModel,
    ROPE_INIT_FUNCTIONS,
    auto_docstring,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    dynamic_rope_update,
    eager_attention_forward,
    maybe_autocast,
    merge_with_config_defaults,
    use_kernel_forward_from_hub,
    use_kernel_func_from_hub,
    use_kernelized_func,
)
from .utils import BaseModelOutputWithPast, CausalLMOutputWithPast, GenericForTokenClassification
from .configuration_apertus import ApertusConfig


class ApertusMLP(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.up_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = mint.nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]
        if config.hidden_act == "xielu":
            self.act_fn = ACT2CLS["xielu"](dtype=getattr(config, "dtype", mindspore.float32))

    def construct(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)))


@use_kernel_forward_from_hub("RMSNorm")
class ApertusRMSNorm(nn.Cell):
    def __init__(self, hidden_size, eps: float = 1e-6):
        super().__init__()
        self.weight = Parameter(mint.ones(hidden_size), name="weight")
        self.variance_epsilon = eps

    def construct(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(mindspore.float32)
        variance = mint.pow(hidden_states, 2).mean(dim=-1, keepdim=True)
        hidden_states = hidden_states * mint.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).astype(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class ApertusRotaryEmbedding(nn.Cell):
    def __init__(self, config: ApertusConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn = self.compute_default_rope_parameters
        if self.rope_type != "default" and self.rope_type in ROPE_INIT_FUNCTIONS:
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.inv_freq = Parameter(inv_freq, name="inv_freq", requires_grad=False)
        self.original_inv_freq = Parameter(inv_freq.copy(), name="original_inv_freq", requires_grad=False)

    @staticmethod
    def compute_default_rope_parameters(
        config: ApertusConfig | None = None,
        device=None,
        seq_len: int | None = None,
    ) -> tuple:
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (
            base ** (mint.arange(0, dim, 2).astype(mindspore.float32) / dim)
        )
        return inv_freq, attention_factor

    @dynamic_rope_update
    def construct(self, x, position_ids):
        inv_freq_expanded = self.inv_freq.reshape(1, -1, 1).astype(mindspore.float32)
        inv_freq_expanded = mint.broadcast_to(inv_freq_expanded, (position_ids.shape[0], inv_freq_expanded.shape[1], 1))
        position_ids_expanded = position_ids.reshape(position_ids.shape[0], 1, -1).astype(mindspore.float32)

        with maybe_autocast(device_type="cpu", enabled=False):
            freqs = mint.matmul(inv_freq_expanded, position_ids_expanded).transpose(0, 2, 1)
            emb = mint.cat((freqs, freqs), dim=-1)
            cos = mint.cos(emb) * self.attention_scaling
            sin = mint.sin(emb) * self.attention_scaling

        return cos.astype(x.dtype), sin.astype(x.dtype)


def rotate_half(x):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mint.cat((-x2, x1), dim=-1)


@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # cos/sin (b, s, d) -> (b, 1, s, d) for unsqueeze_dim=1
    cos = cos.reshape(cos.shape[:unsqueeze_dim] + (1,) + cos.shape[unsqueeze_dim:])
    sin = sin.reshape(sin.shape[:unsqueeze_dim] + (1,) + sin.shape[unsqueeze_dim:])
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


from .utils import repeat_kv


def _eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask,
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    return eager_attention_forward(
        module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
    )


@use_kernelized_func(apply_rotary_pos_emb)
class ApertusAttention(nn.Cell):
    def __init__(self, config: ApertusConfig, layer_idx: int | None = None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = mint.nn.Linear(
            config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = mint.nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = mint.nn.Linear(
            config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = mint.nn.Linear(
            config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias
        )
        self.q_norm = ApertusRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = ApertusRMSNorm(self.head_dim, config.rms_norm_eps)

    def construct(
        self,
        hidden_states,
        position_embeddings,
        attention_mask,
        past_key_values: Cache | None = None,
        cache_position=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = input_shape + (-1, self.head_dim)

        query_states = self.q_proj(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        key_states = self.k_proj(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        value_states = self.v_proj(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        query_states = self.q_norm(query_states)
        key_states = self.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, _eager_attention_forward
        )

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not getattr(self, "training", True) else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(input_shape + (-1,))
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


class ApertusDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: ApertusConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = ApertusAttention(config=config, layer_idx=layer_idx)

        self.mlp = ApertusMLP(config)
        self.attention_layernorm = ApertusRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.feedforward_layernorm = ApertusRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def construct(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        residual = hidden_states
        hidden_states = self.attention_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.feedforward_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class ApertusPreTrainedModel(PreTrainedModel):
    config_class = ApertusConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["ApertusDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]


@auto_docstring
class ApertusModel(ApertusPreTrainedModel):
    def __init__(self, config: ApertusConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = mint.nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.CellList(
            [ApertusDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = ApertusRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = ApertusRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    @auto_docstring
    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        inputs_embeds=None,
        cache_position=None,
        use_cache: bool | None = None,
        **kwargs,
    ):
        if not ((input_ids is None) != (inputs_embeds is None)):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = mint.arange(inputs_embeds.shape[1], dtype=mindspore.int32) + past_seen_tokens

        if position_ids is None:
            position_ids = cache_position.reshape(1, -1)

        causal_mask = create_causal_mask(
            config=self.config,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring
class ApertusForCausalLM(ApertusPreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.model = ApertusModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = mint.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.post_init()

    def loss_function(self, logits, labels, vocab_size=None, **kwargs):
        shift_logits = logits[..., :-1, :].reshape(-1, vocab_size or logits.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1).astype(mindspore.int32)
        loss_fn = mint.nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fn(shift_logits, shift_labels)

    @can_return_tuple
    @auto_docstring
    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        inputs_embeds=None,
        labels=None,
        use_cache: bool | None = None,
        cache_position=None,
        logits_to_keep: int = 0,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) and logits_to_keep > 0 else slice(None)
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class ApertusForTokenClassification(GenericForTokenClassification, ApertusPreTrainedModel):
    pass


__all__ = ["ApertusModel", "ApertusForCausalLM", "ApertusForTokenClassification", "ApertusPreTrainedModel"]
