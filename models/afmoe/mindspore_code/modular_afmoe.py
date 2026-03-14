# Copyright 2025 Arcee AI and the HuggingFace Inc. team. All rights reserved.
# MindSpore AFMoE model

from collections.abc import Callable
from typing import Optional

import mindspore
from mindspore import nn, mint, ops
from mindspore import Parameter

from .utils import (
    ACT2FN,
    ALL_ATTENTION_FUNCTIONS,
    Cache,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    MoeModelOutputWithPast,
    PreTrainedModel,
    ROPE_INIT_FUNCTIONS,
    TransformersKwargs,
    auto_docstring,
    can_return_tuple,
    capture_outputs,
    create_causal_mask,
    create_sliding_window_causal_mask,
    dynamic_rope_update,
    init,
    maybe_autocast,
    merge_with_config_defaults,
    use_kernel_forward_from_hub,
    use_kernel_func_from_hub,
    use_kernelized_func,
)
from .utils import BaseModelOutputWithPast, CausalLMOutputWithPast
from .configuration_afmoe import AfmoeConfig


class AfmoeRotaryEmbedding(nn.Cell):
    def __init__(self, config: AfmoeConfig, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.config = config

        self.rope_type = self.config.rope_parameters["rope_type"]
        rope_init_fn = self.compute_default_rope_parameters
        if self.rope_type != "default":
            rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]
        inv_freq, self.attention_scaling = rope_init_fn(self.config, device)

        self.inv_freq = Parameter(inv_freq, name="inv_freq", requires_grad=False)
        self.original_inv_freq = Parameter(inv_freq.copy(), name="original_inv_freq", requires_grad=False)

    @staticmethod
    def compute_default_rope_parameters(config=None, device=None, seq_len=None):
        base = config.rope_parameters["rope_theta"]
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        attention_factor = 1.0
        inv_freq = 1.0 / (
            base ** (mint.arange(0, dim, 2).astype(mindspore.float32) / dim)
        )
        return inv_freq, attention_factor

    @dynamic_rope_update
    def construct(self, x, position_ids):
        inv_freq_expanded = self.inv_freq.reshape(1, -1, 1).astype(mindspore.float32).broadcast_to((position_ids.shape[0], -1, 1))
        position_ids_expanded = position_ids.reshape(position_ids.shape[0], 1, -1).astype(mindspore.float32)

        freqs = mint.matmul(inv_freq_expanded, position_ids_expanded).transpose(0, 2, 1)
        emb = mint.cat((freqs, freqs), dim=-1)
        cos = mint.cos(emb) * self.attention_scaling
        sin = mint.sin(emb) * self.attention_scaling

        return cos.astype(x.dtype), sin.astype(x.dtype)


@use_kernel_forward_from_hub("RMSNorm")
class AfmoeRMSNorm(nn.Cell):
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


class AfmoeMLP(nn.Cell):
    def __init__(self, config, intermediate_size=None):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size if intermediate_size is None else intermediate_size
        self.gate_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = mint.nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = mint.nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def construct(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class AfmoeTokenChoiceRouter(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        self.route_scale = config.route_scale
        self.gate = mint.nn.Linear(config.hidden_size, config.num_experts, bias=False)

    def construct(self, hidden_states, expert_bias):
        _, _, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_dim)
        scores = mint.sigmoid(self.gate(hidden_states).astype(mindspore.float32))
        _, selected_experts = mint.topk(scores + expert_bias, k=self.top_k, dim=1)
        top_scores = mint.gather(scores, 1, selected_experts)
        denominator = top_scores.sum(dim=-1, keepdim=True) + 1e-20
        top_scores = top_scores / denominator
        top_scores = top_scores * self.route_scale
        return top_scores, selected_experts


class AfmoeExperts(nn.CellList):
    def __init__(self, config: AfmoeConfig):
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.num_experts = config.num_experts
        for _ in range(self.num_experts):
            self.append(AfmoeMLP(config, intermediate_size=config.moe_intermediate_size))

    def construct(self, hidden_states, selected_experts, routing_weights):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        if seq_len == 0:
            return mint.zeros((batch_size, 0, hidden_dim), dtype=hidden_states.dtype)
        hidden_states_flat = hidden_states.reshape(-1, hidden_dim)
        top_k = selected_experts.shape[-1]

        token_indices = mint.repeat_interleave(
            mint.arange(hidden_states_flat.shape[0], dtype=mindspore.int32), top_k, dim=0
        )
        expert_indices = selected_experts.reshape(-1)
        routing_weights_flat = routing_weights.reshape(-1)

        sorting = mint.argsort(expert_indices, stable=True)
        token_indices = mint.gather(token_indices, 0, sorting)
        expert_indices = mint.gather(expert_indices, 0, sorting)
        routing_weights_flat = mint.gather(routing_weights_flat, 0, sorting)

        dispatched_tokens = mint.gather(hidden_states_flat, 0, token_indices.reshape(-1, 1).broadcast_to((-1, hidden_dim)))
        expert_outputs = mint.zeros_like(dispatched_tokens)

        unique_experts, counts = mint.unique_consecutive(expert_indices, return_counts=True)
        start = 0
        for i in range(unique_experts.shape[0]):
            expert_id = int(unique_experts[i])
            count = int(counts[i])
            if count == 0:
                continue
            end = start + count
            expert_input = dispatched_tokens[start:end]
            expert_output = self[expert_id](expert_input)
            expert_outputs[start:end] = expert_output
            start = end

        weighted_outputs = (expert_outputs.astype(mindspore.float32) * routing_weights_flat.reshape(-1, 1)).astype(hidden_states.dtype)
        num_segments = batch_size * seq_len
        aggregated = ops.UnsortedSegmentSum()(weighted_outputs, token_indices.astype(mindspore.int32), num_segments)
        return aggregated.reshape(batch_size, seq_len, hidden_dim)


class AfmoeMoE(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.router = AfmoeTokenChoiceRouter(config)
        self.shared_experts = AfmoeMLP(config, config.moe_intermediate_size * config.num_shared_experts)
        self.experts = AfmoeExperts(config)
        self.expert_bias = Parameter(mint.zeros(config.num_experts), name="expert_bias", requires_grad=False)

    def construct(self, hidden_states):
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.reshape(-1, hidden_dim)
        top_scores, selected_experts = self.router(hidden_states, self.expert_bias)
        top_scores = top_scores.reshape(batch_size, seq_len, self.config.num_experts_per_tok)
        selected_experts = selected_experts.reshape(batch_size, seq_len, self.config.num_experts_per_tok)
        shared_output = self.shared_experts(hidden_states_flat).reshape(batch_size, seq_len, hidden_dim)
        routed_output = self.experts(hidden_states, selected_experts, top_scores)
        return shared_output + routed_output


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mint.cat((-x2, x1), dim=-1)


@use_kernel_func_from_hub("rotary_pos_emb")
def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    cos = mint.unsqueeze(cos, unsqueeze_dim)
    sin = mint.unsqueeze(sin, unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states, n_rep: int):
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states.reshape(batch, num_key_value_heads, 1, slen, head_dim).broadcast_to((batch, num_key_value_heads, n_rep, slen, head_dim))
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module,
    query,
    key,
    value,
    attention_mask=None,
    scaling=1.0,
    dropout=0.0,
    **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attn_weights = mint.matmul(query, key_states.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights, dim=-1)
    attn_output = mint.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


ALL_ATTENTION_FUNCTIONS._impls["eager"] = eager_attention_forward


@use_kernelized_func(apply_rotary_pos_emb)
class AfmoeAttention(nn.Cell):
    def __init__(self, config: AfmoeConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = mint.nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = mint.nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = mint.nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = mint.nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.is_local_attention = config.layer_types[layer_idx] == "sliding_attention"
        self.sliding_window = config.sliding_window if self.is_local_attention else None

        self.q_norm = AfmoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = AfmoeRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.gate_proj = mint.nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)

    def construct(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_value: Cache | None = None,
        cache_position=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).reshape(hidden_shape)
        key_states = self.k_proj(hidden_states).reshape(hidden_shape)
        value_states = self.v_proj(hidden_states).reshape(hidden_shape)
        gate_states = self.gate_proj(hidden_states)

        query_states = self.q_norm(query_states).transpose(0, 2, 1, 3)
        key_states = self.k_norm(key_states).transpose(0, 2, 1, 3)
        value_states = value_states.transpose(0, 2, 1, 3)

        if self.is_local_attention:
            cos, sin = position_embeddings
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        output, _ = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask=attention_mask,
            dropout=self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window,
            **kwargs,
        )

        output = output.reshape(*input_shape, -1)
        output = output * mint.sigmoid(gate_states)
        attn_output = self.o_proj(output)
        return attn_output, None


class AfmoeDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: AfmoeConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.self_attn = AfmoeAttention(config=config, layer_idx=layer_idx)
        self.attention_type = config.layer_types[layer_idx]

        self.input_layernorm = AfmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = AfmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.pre_mlp_layernorm = AfmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_mlp_layernorm = AfmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.moe_enabled = layer_idx >= config.num_dense_layers
        if self.moe_enabled:
            self.mlp = AfmoeMoE(config)
        else:
            self.mlp = AfmoeMLP(config)

    def construct(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value: Cache | None = None,
        use_cache=None,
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
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.pre_mlp_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_mlp_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class AfmoePreTrainedModel(PreTrainedModel):
    config_class = AfmoeConfig
    base_model_prefix = "model"

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, AfmoeTokenChoiceRouter):
            init.zeros_(module.gate.weight)
        elif isinstance(module, AfmoeMoE):
            init.zeros_(module.expert_bias)


@auto_docstring
class AfmoeModel(AfmoePreTrainedModel):
    def __init__(self, config: AfmoeConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = mint.nn.Embedding(config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id)
        self.layers = nn.CellList(
            [AfmoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = AfmoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = AfmoeRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    @auto_docstring
    @merge_with_config_defaults
    @capture_outputs
    def construct(
        self,
        input_ids=None,
        attention_mask=None,
        inputs_embeds=None,
        position_ids=None,
        past_key_values: Cache | None = None,
        cache_position=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = mint.arange(
                past_seen_tokens,
                past_seen_tokens + inputs_embeds.shape[1],
                dtype=mindspore.int32,
            )
        if position_ids is None:
            position_ids = mint.unsqueeze(cache_position, 0)

        if not isinstance(attention_mask, dict):
            causal_mask_mapping = attention_mask
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            }
        else:
            causal_mask_mapping = attention_mask

        hidden_states = inputs_embeds
        if self.config.mup_enabled:
            hidden_states = hidden_states * (self.config.hidden_size**0.5)

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        for decoder_layer in self.layers:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


@auto_docstring
class AfmoeForCausalLM(AfmoePreTrainedModel, GenerationMixin):
    def __init__(self, config):
        super().__init__(config)
        self.model = AfmoeModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = mint.nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def loss_function(self, logits, labels, vocab_size=None, **kwargs):
        shift_logits = logits[..., :-1, :].reshape(-1, vocab_size or logits.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1)
        return mint.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)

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
        use_cache=None,
        cache_position=None,
        logits_to_keep=0,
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
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )


__all__ = ["AfmoeForCausalLM", "AfmoeModel", "AfmoePreTrainedModel"]
