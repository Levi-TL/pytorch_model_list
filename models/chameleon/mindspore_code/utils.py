# Copyright 2025 Chameleon MindSpore utils
import os
import json
import math
from typing import Optional, Union, Dict, Any, List, Tuple

import mindspore
from mindspore import nn, mint


# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.is_encoder_decoder = kwargs.pop("is_encoder_decoder", False)
        self.output_attentions = kwargs.pop("output_attentions", False)
        self.output_hidden_states = kwargs.pop("output_hidden_states", False)
        self.use_return_dict = kwargs.pop("use_return_dict", True)
        self.use_cache = kwargs.pop("use_cache", True)
        for key, value in kwargs.items():
            setattr(self, key, value)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: Union[str, os.PathLike], **kwargs):
        if os.path.isdir(pretrained_model_name_or_path):
            config_path = os.path.join(pretrained_model_name_or_path, "config.json")
        else:
            config_path = pretrained_model_name_or_path
        with open(config_path, "r") as f:
            config_dict = json.load(f)
        config_dict.update(kwargs)
        return cls(**config_dict)


class PreTrainedModel(nn.Cell):
    config_class = None
    base_model_prefix = "model"

    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    def post_init(self):
        self.init_weights()

    def init_weights(self):
        for _, cell in self.cells_and_names():
            if isinstance(cell, mint.nn.Linear):
                cell.weight.set_data(mint.normal(0.0, self.config.initializer_range, cell.weight.shape))
                if cell.bias is not None:
                    cell.bias.set_data(mint.zeros(cell.bias.shape))
            elif isinstance(cell, nn.Embedding):
                cell.embedding_table.set_data(mint.normal(0.0, self.config.initializer_range, cell.embedding_table.shape))


# ---------- Model Outputs ----------
class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __getitem__(self, item):
        if isinstance(item, int):
            # Integer index - return by position
            values = [v for k, v in self.__dict__.items() if not k.startswith("_")]
            return values[item]
        elif isinstance(item, slice):
            # Slice - return tuple of values
            values = [v for k, v in self.__dict__.items() if not k.startswith("_")]
            return tuple(values[item])
        # String key - return by attribute name
        return getattr(self, item)

    def __iter__(self):
        return iter(self.__dict__.values())

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


class BaseModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class CausalLMOutputWithPast(ModelOutput):
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        self.key_cache = []
        self.value_cache = []
        for k, v in kwargs.items():
            setattr(self, k, v)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # Simple cache implementation: concatenate with existing cache
        if layer_idx < len(self.key_cache):
            # Concatenate along sequence dimension
            key_states = mint.cat([self.key_cache[layer_idx], key_states], axis=2)
            value_states = mint.cat([self.value_cache[layer_idx], value_states], axis=2)
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            # First time for this layer
            while len(self.key_cache) <= layer_idx:
                self.key_cache.append(None)
                self.value_cache.append(None)
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        return key_states, value_states

    def get_seq_length(self, layer_idx=0):
        if layer_idx < len(self.key_cache) and self.key_cache[layer_idx] is not None:
            return self.key_cache[layer_idx].shape[2]
        return 0


class DynamicCache(Cache):
    """Dynamic cache that grows with sequence length"""
    pass


# ---------- Activations ----------
def gelu(x):
    return mint.nn.functional.gelu(x)


def relu(x):
    return mint.nn.functional.relu(x)


def silu(x):
    return mint.nn.functional.silu(x)


def selu(x):
    return mint.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
}


# ---------- RoPE ----------
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return mint.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors."""
    cos = mint.unsqueeze(cos, unsqueeze_dim)
    sin = mint.unsqueeze(sin, unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


# ---------- Attention ----------
def repeat_kv(hidden_states: mindspore.Tensor, n_rep: int):
    """
    Multi-Query Attention key/value repeat.
    From (batch, num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = mint.unsqueeze(hidden_states, 2)
    hidden_states = mint.broadcast_to(hidden_states, (batch, num_key_value_heads, n_rep, slen, head_dim))
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Cell,
    query: mindspore.Tensor,
    key: mindspore.Tensor,
    value: mindspore.Tensor,
    attention_mask: Optional[mindspore.Tensor] = None,
    scaling: float = 1.0,
    dropout: float = 0.0,
    **kwargs
):
    """Standard eager attention implementation"""
    num_key_value_groups = getattr(module, 'num_key_value_groups', 1)
    if num_key_value_groups > 1:
        key_states = repeat_kv(key, num_key_value_groups)
        value_states = repeat_kv(value, num_key_value_groups)
    else:
        key_states = key
        value_states = value

    attn_weights = mint.matmul(query, key_states.swapaxes(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = mint.nn.functional.softmax(attn_weights, dim=-1, dtype=mindspore.float32).to(query.dtype)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = mint.matmul(attn_weights, value_states)
    attn_output = attn_output.swapaxes(1, 2)

    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}

    def get_interface(self, impl_name, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()


# ---------- Masking ----------
def create_causal_mask(
    config,
    inputs_embeds: mindspore.Tensor,
    attention_mask: Optional[mindspore.Tensor] = None,
    cache_position: Optional[mindspore.Tensor] = None,
    past_key_values: Optional[Cache] = None,
    position_ids: Optional[mindspore.Tensor] = None,
):
    """Create causal attention mask"""
    bsz, seq_len, _ = inputs_embeds.shape

    if attention_mask is None:
        return None

    # Convert attention_mask to causal mask
    dtype = inputs_embeds.dtype
    min_dtype = mindspore.tensor(float('-inf'), dtype=dtype)

    # Create causal mask (lower triangular is 0, upper is min_dtype)
    causal_mask = mint.zeros((seq_len, seq_len), dtype=dtype)
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            causal_mask[i, j] = min_dtype

    # Handle batch dimension
    causal_mask = mint.broadcast_to(causal_mask[None, None, :, :], (bsz, 1, seq_len, seq_len))

    # Combine with attention_mask
    if attention_mask.ndim == 2:
        mask_expanded = attention_mask[:, None, None, :].to(dtype)
        causal_mask = causal_mask + (1.0 - mask_expanded) * min_dtype

    return causal_mask


# ---------- Layer Norm ----------
class RMSNorm(nn.Cell):
    """RMSNorm equivalent to T5LayerNorm"""
    def __init__(self, hidden_size, eps: float = 1e-6):
        super().__init__()
        self.weight = mindspore.Parameter(mint.ones(hidden_size))
        self.variance_epsilon = eps

    def construct(self, hidden_states: mindspore.Tensor):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(mindspore.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * mint.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


# ---------- Gradient Checkpointing ----------
class GradientCheckpointingLayer(nn.Cell):
    """Layer base class that supports gradient checkpointing"""
    def __init__(self):
        super().__init__()


# ---------- Generation Mixin ----------
class GenerationMixin:
    """Simple generation mixin"""
    def generate(self, input_ids, max_new_tokens=100, **kwargs):
        """Simplified generation method"""
        for _ in range(max_new_tokens):
            outputs = self(input_ids=input_ids)
            logits = outputs.logits
            next_token_logits = logits[:, -1, :]
            next_token = mint.argmax(next_token_logits, dim=-1, keepdim=True)
            input_ids = mint.cat([input_ids, next_token], dim=1)
        return input_ids


# ---------- Logging ----------
class _Logger:
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def warning_once(self, *a, **k): pass
    def error(self, *a, **k): pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()


# ---------- Decorators ----------
def can_return_tuple(func):
    return func


# ---------- Model utilities ----------
class RopeParameters:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def dynamic_rope_update(func):
    """RoPE dynamic update decorator"""
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper
