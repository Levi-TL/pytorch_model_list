# Copyright 2024 The Rhymes-AI Teams Authors and The HuggingFace Inc. team. All rights reserved.
# Aria model (MindSpore)

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Optional

import mindspore
from mindspore import nn, mint
from mindspore import Parameter

from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    Cache,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    PreTrainedModel,
    ROPE_INIT_FUNCTIONS,
    TransformersKwargs,
    Unpack,
    auto_docstring,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    dynamic_rope_update,
    eager_attention_forward,
    histc,
    index_copy,
    init,
    masked_scatter,
    maybe_autocast,
    merge_with_config_defaults,
    torch_compilable_check,
    use_kernel_forward_from_hub,
    use_kernel_func_from_hub,
    use_kernelized_func,
)
from .utils import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    ModelOutput,
)
from .auto_stub import AutoModel
from .configuration_aria import AriaConfig, AriaTextConfig


@use_kernel_forward_from_hub("RMSNorm")
class AriaTextRMSNorm(nn.Cell):
    def __init__(self, hidden_size, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = Parameter(mint.ones(hidden_size), name="weight")
        self.variance_epsilon = eps

    def construct(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.astype(mindspore.float32)
        variance = mint.pow(hidden_states, 2).mean(axis=-1, keep_dims=True)
        hidden_states = hidden_states * mint.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).astype(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class AriaProjectorMLP(nn.Cell):
    def __init__(self, in_features, hidden_features, output_dim):
        super().__init__()
        self.linear_in = mint.nn.Linear(in_features, hidden_features, bias=False)
        self.linear_out = mint.nn.Linear(hidden_features, output_dim, bias=False)
        self.act = ACT2FN["gelu_new"]

    def construct(self, hidden_states):
        hidden_states = self.act(self.linear_in(hidden_states))
        hidden_states = self.linear_out(hidden_states)
        return hidden_states


class AriaCrossAttention(nn.Cell):
    """Manual q,k,v projection + manual attention (no nn.MultiheadAttention)."""

    def __init__(self, config: AriaConfig, dropout_rate: float = 0):
        super().__init__()
        hidden_size = config.vision_config.hidden_size
        num_heads = config.vision_config.num_attention_heads
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scaling = self.head_dim**-0.5
        self.q_proj = mint.nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = mint.nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = mint.nn.Linear(hidden_size, hidden_size, bias=False)
        self.linear = mint.nn.Linear(hidden_size, hidden_size)
        self.dropout = mint.nn.Dropout(p=dropout_rate)
        self.layer_norm = mint.nn.LayerNorm((hidden_size,))
        self.layer_norm_kv = mint.nn.LayerNorm((hidden_size,))

    def construct(self, key_value_states, hidden_states, attn_mask=None):
        batch, seq_q, _ = hidden_states.shape
        seq_kv = key_value_states.shape[1]
        query = self.q_proj(self.layer_norm(hidden_states))
        key_value_states = self.layer_norm_kv(key_value_states)
        key = self.k_proj(key_value_states)
        value = self.v_proj(key_value_states)

        query = query.reshape(batch, seq_q, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        key = key.reshape(batch, seq_kv, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        value = value.reshape(batch, seq_kv, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)

        attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * self.scaling
        if attn_mask is not None:
            attn_weights = attn_weights + attn_mask
        attn_weights = mint.softmax(attn_weights.astype(mindspore.float32), dim=-1).astype(query.dtype)
        attn_output = mint.matmul(attn_weights, value)
        attn_output = attn_output.transpose(0, 2, 1, 3).reshape(batch, seq_q, -1)
        attn_output = self.dropout(self.linear(attn_output))
        return attn_output


class AriaProjector(nn.Cell):
    def __init__(self, config: AriaConfig):
        super().__init__()
        self.patch_to_query_dict = config.projector_patch_to_query_dict
        self.in_features = config.vision_config.hidden_size
        self.num_heads = config.vision_config.num_attention_heads
        self.kv_dim = config.vision_config.hidden_size
        self.hidden_features = config.text_config.hidden_size
        self.output_dim = config.text_config.hidden_size
        self.query = Parameter(
            mint.zeros((config.max_value_projector_patch_to_query_dict, self.in_features)), name="query"
        )
        self.cross_attn = AriaCrossAttention(config)
        self.layer_norm = mint.nn.LayerNorm((self.in_features,))
        self.feed_forward = AriaProjectorMLP(self.in_features, self.hidden_features, self.output_dim)

    def construct(self, key_value_states, attn_mask=None):
        batch_size, num_patches = key_value_states.shape[0], key_value_states.shape[1]
        if num_patches not in self.patch_to_query_dict:
            raise KeyError(
                f"Number of patches {num_patches} not found in patch_to_query_dict amongst possible values {list(self.patch_to_query_dict.keys())}."
            )
        query_num = self.patch_to_query_dict[num_patches]
        queries = self.query[:query_num].reshape(1, query_num, -1).broadcast_to((batch_size, query_num, -1))
        if attn_mask is not None:
            attn_mask = mint.repeat_interleave(attn_mask, self.num_heads, dim=0)
            attn_mask = attn_mask.reshape(-1, 1, attn_mask.shape[-1]).broadcast_to(
                (-1, queries.shape[1], attn_mask.shape[-1])
            )
            attn_mask = attn_mask.reshape(batch_size, self.num_heads, queries.shape[1], attn_mask.shape[-1])
        attention_out = self.cross_attn(key_value_states, queries, attn_mask=attn_mask)
        out = self.feed_forward(self.layer_norm(attention_out))
        return out


class AriaSharedExpertsMLP(nn.Cell):
    def __init__(self, config: AriaTextConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size * config.moe_num_shared_experts
        self.gate_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = mint.nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def sequential_experts_gemm(token_states, expert_weights, tokens_per_expert):
    num_tokens = token_states.shape[0]
    out_features = expert_weights.shape[-1]
    output = mint.zeros((num_tokens, out_features), dtype=token_states.dtype)
    tpe = tokens_per_expert
    if hasattr(tpe, "asnumpy"):
        tpe = tpe.asnumpy()
    cumsum_num_tokens = mint.cumsum(mindspore.Tensor(tpe, dtype=mindspore.int32), dim=0)
    zero_tensor = mint.zeros((1,), dtype=mindspore.int32)
    cumsum_num_tokens = mint.cat((zero_tensor, cumsum_num_tokens), dim=0)
    cumsum_arr = cumsum_num_tokens.asnumpy() if hasattr(cumsum_num_tokens, "asnumpy") else cumsum_num_tokens
    for expert_num in range(expert_weights.shape[0]):
        start = int(cumsum_arr[expert_num])
        end = int(cumsum_arr[expert_num + 1])
        if start >= end:
            continue
        tokens = token_states[start:end]
        out = mint.matmul(tokens, expert_weights[expert_num])
        row_indices = mint.arange(start, end, dtype=mindspore.int32)
        output = index_copy(output, 0, row_indices, out)
    return output


class AriaGroupedExpertsGemm(nn.Cell):
    def __init__(self, in_features, out_features, groups):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.groups = groups
        self.weight = Parameter(mint.empty((groups, in_features, out_features)), name="weight")

    def construct(self, input_tensor, tokens_per_expert):
        return sequential_experts_gemm(input_tensor, self.weight, tokens_per_expert)


class AriaExperts(nn.Cell):
    def __init__(self, config: AriaTextConfig) -> None:
        super().__init__()
        self.config = config
        self.fc1 = AriaGroupedExpertsGemm(
            config.hidden_size, config.intermediate_size * 2, config.moe_num_experts
        )
        self.fc2 = AriaGroupedExpertsGemm(config.intermediate_size, config.hidden_size, config.moe_num_experts)

    def route_tokens_to_experts(self, router_logits):
        top_logits, top_indices = mint.topk(router_logits, k=self.config.moe_topk, dim=1)
        scores = mint.softmax(top_logits, dim=-1)
        return top_indices, scores

    def construct(self, hidden_states, router_logits):
        top_k_index, top_k_weights = self.route_tokens_to_experts(router_logits)
        original_dtype = top_k_index.dtype
        tokens_per_expert = histc(
            top_k_index.reshape(-1).astype(mindspore.float32),
            bins=self.config.moe_num_experts,
            min_val=0,
            max_val=self.config.moe_num_experts - 1,
        ).astype(original_dtype)
        indices = top_k_index
        flatten_indices = indices.reshape(-1)
        sorted_indices = mint.argsort(flatten_indices)
        idx = sorted_indices // self.config.moe_topk
        idx_expanded = idx.reshape(-1, 1)
        idx_expanded = mint.broadcast_to(idx_expanded, (idx_expanded.shape[0], hidden_states.shape[1]))
        permuted_tokens = mint.gather(hidden_states, 0, idx_expanded)
        fc1_output = self.fc1(permuted_tokens, tokens_per_expert)
        chunk_size = fc1_output.shape[-1] // 2
        parts = mint.split(fc1_output, chunk_size, dim=-1)
        projection, gate = parts[0], parts[1]
        fc1_output = silu(projection) * gate
        expert_output = self.fc2(fc1_output, tokens_per_expert)
        unpermuted_tokens = mint.zeros(
            (top_k_weights.shape[0] * self.config.moe_topk, expert_output.shape[1]),
            dtype=expert_output.dtype,
        )
        unpermuted_tokens = index_copy(unpermuted_tokens, 0, sorted_indices, expert_output)
        unpermuted_tokens = unpermuted_tokens.reshape(-1, self.config.moe_topk, expert_output.shape[1])
        output = (unpermuted_tokens * top_k_weights.reshape(-1, self.config.moe_topk, 1)).sum(dim=1)
        return output


def silu(x):
    return x * mint.sigmoid(x)


class AriaTextMoELayer(nn.Cell):
    def __init__(self, config: AriaTextConfig):
        super().__init__()
        self.router = mint.nn.Linear(config.hidden_size, config.moe_num_experts, bias=False)
        self.experts = AriaExperts(config)
        self.shared_experts = AriaSharedExpertsMLP(config)
        self.config = config

    def construct(self, hidden_states):
        original_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
        router_logits = self.router(hidden_states)
        expert_output = self.experts(hidden_states, router_logits).reshape(original_shape)
        shared_expert_output = self.shared_experts(hidden_states.reshape(original_shape))
        return expert_output + shared_expert_output


def rotate_half(x):
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return mint.cat((-x2, x1), dim=-1)


@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = cos.reshape(cos.shape[:unsqueeze_dim] + (1,) + cos.shape[unsqueeze_dim:])
    sin = sin.reshape(sin.shape[:unsqueeze_dim] + (1,) + sin.shape[unsqueeze_dim:])
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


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
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = mint.matmul(query, key_states.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights.astype(mindspore.float32), dim=-1).astype(query.dtype)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout)
    attn_output = mint.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


from .utils import repeat_kv


@use_kernelized_func(apply_rotary_pos_emb)
class AriaTextAttention(nn.Cell):
    def __init__(self, config: AriaTextConfig, layer_idx: int):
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

    def construct(
        self,
        hidden_states,
        position_embeddings=None,
        attention_mask=None,
        past_key_values: Cache | None = None,
        cache_position=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = input_shape + (-1, self.head_dim)
        query_states = self.q_proj(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        key_states = self.k_proj(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
        value_states = self.v_proj(hidden_states).reshape(hidden_shape).transpose(0, 2, 1, 3)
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


class AriaTextDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: AriaTextConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = AriaTextAttention(config=config, layer_idx=layer_idx)
        self.mlp = AriaTextMoELayer(config)
        self.input_layernorm = AriaTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = AriaTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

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
        hidden_states = self.input_layernorm(hidden_states)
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
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class AriaTextPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    _no_split_modules = ["AriaTextDecoderLayer", "AriaGroupedExpertsGemm"]
    supports_gradient_checkpointing = True
    _skip_keys_device_placement = "past_key_values"

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AriaGroupedExpertsGemm):
            init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)


@auto_docstring
class AriaPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["AriaDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AriaProjector):
            init.trunc_normal_(module.query, std=self.config.initializer_range)


class AriaTextRotaryEmbedding(nn.Cell):
    def __init__(self, config: AriaTextConfig, device=None):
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
        config: AriaTextConfig | None = None,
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


@auto_docstring
class AriaTextModel(AriaTextPreTrainedModel):
    def __init__(self, config: AriaTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = mint.nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.CellList(
            [AriaTextDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = AriaTextRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = AriaTextRotaryEmbedding(config=config)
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
        position_embeddings = self.rotary_emb(hidden_states, position_ids=position_ids)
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

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value


@auto_docstring
class AriaTextForCausalLM(AriaTextPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: AriaTextConfig):
        super().__init__(config)
        self.model = AriaTextModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = mint.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def loss_function(self, logits, labels, vocab_size=None, **kwargs):
        shift_logits = logits[..., :-1, :].reshape(-1, vocab_size or logits.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1).astype(mindspore.int32)
        loss_fn = mint.nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fn(shift_logits, shift_labels)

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


@dataclass
class AriaCausalLMOutputWithPast(ModelOutput):
    loss: Optional = None
    logits: Optional = None
    past_key_values: Cache | None = None
    hidden_states: tuple | None = None
    attentions: tuple | None = None
    image_hidden_states: Optional = None


class AriaModelOutputWithPast(BaseModelOutputWithPast):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, image_hidden_states=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
        )
        self.image_hidden_states = image_hidden_states


@auto_docstring
class AriaModel(AriaPreTrainedModel):
    def __init__(self, config: AriaConfig):
        super().__init__(config)
        self.vision_tower = AutoModel.from_config(config.vision_config)
        self.multi_modal_projector = AriaProjector(config)
        self.language_model = AutoModel.from_config(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    @can_return_tuple
    @merge_with_config_defaults
    def get_image_features(
        self,
        pixel_values,
        pixel_mask=None,
        vision_feature_layer: int = -1,
        output_hidden_states: bool | None = None,
        **kwargs,
    ):
        patch_attention_mask = self._create_patch_attention_mask(pixel_mask)
        tower_kwargs = {k: v for k, v in kwargs.items() if k != "return_dict"}
        image_outputs = self.vision_tower(
            pixel_values,
            patch_attention_mask=patch_attention_mask,
            output_hidden_states=True,
            return_dict=True,
            **tower_kwargs,
        )
        image_attn_mask = None
        if patch_attention_mask is not None:
            flattened_mask = patch_attention_mask.reshape(patch_attention_mask.shape[0], -1)
            image_attn_mask = mint.logical_not(flattened_mask)
        selected_image_feature = image_outputs.hidden_states[vision_feature_layer]
        image_outputs.pooler_output = self.multi_modal_projector(selected_image_feature, attn_mask=image_attn_mask)
        return image_outputs

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features):
        image_token_id = getattr(self.config, "image_token_index", getattr(self.config, "image_token_id", 9))
        if input_ids is None:
            emb = self.get_input_embeddings()
            img_id = mindspore.Tensor([image_token_id], mindspore.int32)
            embed_img = emb(img_id).reshape(1, -1)
            special_image_mask = (inputs_embeds == embed_img).all(dim=-1)
        else:
            special_image_mask = input_ids == image_token_id
        n_image_tokens = int(special_image_mask.astype(mindspore.float32).sum())
        n_image_features = image_features.shape[0] * image_features.shape[1]
        special_image_mask = special_image_mask.reshape(-1, 1).broadcast_to(inputs_embeds.shape)
        n_masked = n_image_tokens * inputs_embeds.shape[-1]
        n_feat = image_features.size
        torch_compilable_check(
            n_masked == n_feat,
            f"Image features and image tokens do not match, tokens: {n_image_tokens}, features: {n_image_features}",
        )
        return special_image_mask

    @can_return_tuple
    def construct(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_mask=None,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        inputs_embeds=None,
        use_cache: bool | None = None,
        cache_position=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image_features = None
        if pixel_values is not None and inputs_embeds.shape[1] != 1:
            image_features = self.get_image_features(
                pixel_values=pixel_values,
                pixel_mask=pixel_mask,
                vision_feature_layer=self.config.vision_feature_layer,
                return_dict=True,
            ).pooler_output
            image_features = image_features.astype(inputs_embeds.dtype)
            special_image_mask = self.get_placeholder_mask(
                input_ids, inputs_embeds=inputs_embeds, image_features=image_features
            )
            inputs_embeds = masked_scatter(inputs_embeds, special_image_mask, image_features)
        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )
        return AriaModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            past_key_values=outputs.past_key_values if use_cache else None,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_hidden_states=image_features if pixel_values is not None else None,
        )

    def _create_patch_attention_mask(self, pixel_mask):
        if pixel_mask is None:
            return None
        p = self.vision_tower.config.patch_size
        h, w = pixel_mask.shape[-2], pixel_mask.shape[-1]
        nh, nw = h // p, w // p
        pm = pixel_mask.reshape(-1, nh, p, nw, p)
        patches_subgrid = pm.sum(dim=(2, 4))
        return patches_subgrid > 0


@auto_docstring
class AriaForConditionalGeneration(AriaPreTrainedModel, GenerationMixin):
    def __init__(self, config: AriaConfig):
        super().__init__(config)
        self.model = AriaModel(config)
        self.lm_head = mint.nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.lm_head

    def get_image_features(
        self,
        pixel_values,
        pixel_mask=None,
        vision_feature_layer: int = -1,
        **kwargs,
    ):
        return self.model.get_image_features(
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
            vision_feature_layer=vision_feature_layer,
            **kwargs,
        )

    def loss_function(self, logits, labels, vocab_size=None, **kwargs):
        shift_logits = logits[..., :-1, :].reshape(-1, vocab_size or logits.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1).astype(mindspore.int32)
        loss_fn = mint.nn.CrossEntropyLoss(ignore_index=-100)
        return loss_fn(shift_logits, shift_labels)

    @can_return_tuple
    def construct(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_mask=None,
        attention_mask=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        inputs_embeds=None,
        labels=None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        cache_position=None,
        **kwargs,
    ):
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_mask=pixel_mask,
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
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
            )
        return AriaCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_mask=None,
        attention_mask=None,
        cache_position=None,
        logits_to_keep=None,
        is_first_iteration=False,
        **kwargs,
    ):
        model_inputs = {"input_ids": input_ids}
        if inputs_embeds is not None:
            model_inputs["inputs_embeds"] = inputs_embeds
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask
        if cache_position is not None:
            model_inputs["cache_position"] = cache_position
        if logits_to_keep is not None:
            model_inputs["logits_to_keep"] = logits_to_keep
        if is_first_iteration or not kwargs.get("use_cache", True):
            model_inputs["pixel_values"] = pixel_values
            model_inputs["pixel_mask"] = pixel_mask
        return model_inputs


__all__ = [
    "AriaForConditionalGeneration",
    "AriaPreTrainedModel",
    "AriaTextPreTrainedModel",
    "AriaTextModel",
    "AriaModel",
    "AriaTextForCausalLM",
]
