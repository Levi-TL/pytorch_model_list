# BART MindSpore utils: no torch, uses mint.

import os
import json
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple

import mindspore
from mindspore import nn, mint

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.output_attentions = kwargs.pop("output_attentions", False)
        self.output_hidden_states = kwargs.pop("output_hidden_states", False)
        self.use_return_dict = kwargs.pop("use_return_dict", True)
        self.use_cache = kwargs.pop("use_cache", True)
        self.num_labels = kwargs.pop("num_labels", 2)
        self.problem_type = kwargs.pop("problem_type", None)
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        config_dict = {k: v for k, v in self.__dict__.items() if k != "kwargs" and not k.startswith("_")}
        with open(os.path.join(save_directory, "config.json"), "w") as f:
            json.dump(config_dict, f, indent=2)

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


class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())

    def __getitem__(self, k):
        if isinstance(k, str):
            return getattr(self, k)
        return self.to_tuple()[k]


class BaseModelOutput(ModelOutput):
    pass


class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class Seq2SeqModelOutput(ModelOutput):
    pass


class Seq2SeqLMOutput(ModelOutput):
    pass


class Seq2SeqSequenceClassifierOutput(ModelOutput):
    pass


class Seq2SeqQuestionAnsweringModelOutput(ModelOutput):
    pass


class CausalLMOutputWithCrossAttentions(ModelOutput):
    pass


# ---------- Cache ----------
class Cache:
    """Base cache interface."""
    def __init__(self, config=None, **kwargs):
        self.config = config

    def get_seq_length(self, layer_idx=0):
        return 0


class _DynamicLayer:
    def __init__(self):
        self.keys = None
        self.values = None
        self.is_initialized = False

    def update(self, key_states, value_states, layer_idx=None, cache_kwargs=None):
        if not self.is_initialized:
            self.keys = key_states
            self.values = value_states
            self.is_initialized = True
            return key_states, value_states
        self.keys = mint.cat([self.keys, key_states], dim=-2)
        self.values = mint.cat([self.values, value_states], dim=-2)
        return self.keys, self.values

    def get_seq_length(self):
        if not self.is_initialized or self.keys is None or 0 in self.keys.shape:
            return 0
        return self.keys.shape[-2]


class DynamicCache(Cache):
    def __init__(self, ddp_cache_data=None, config=None, **kwargs):
        self.layers = []
        if config is not None:
            n_layers = getattr(config, "decoder_layers", None) or getattr(config, "num_hidden_layers", 12)
            self.layers = [_DynamicLayer() for _ in range(n_layers)]

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        while len(self.layers) <= layer_idx:
            self.layers.append(_DynamicLayer())
        return self.layers[layer_idx].update(key_states, value_states, layer_idx, cache_kwargs)

    def get_seq_length(self, layer_idx=0):
        if layer_idx >= len(self.layers):
            return 0
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, cache_position, layer_idx=0):
        seq_len = self.get_seq_length(layer_idx)
        q_len = cache_position.shape[0]
        return seq_len + q_len, 0

    def __len__(self):
        return len(self.layers)


class EncoderDecoderCache:
    def __init__(self, self_attention_cache, cross_attention_cache=None):
        self.self_attention_cache = self_attention_cache
        self.cross_attention_cache = cross_attention_cache or self_attention_cache
        n = len(self.cross_attention_cache)
        self.is_updated = {i: False for i in range(n)}

    def get_seq_length(self, layer_idx=0):
        return self.self_attention_cache.get_seq_length(layer_idx)

    def __len__(self):
        return len(self.self_attention_cache)


# ---------- Masking (BART-compatible API) ----------
def create_bidirectional_mask(config, inputs_embeds, attention_mask, encoder_hidden_states=None, **kwargs):
    embeds = encoder_hidden_states if encoder_hidden_states is not None else inputs_embeds
    if attention_mask is None:
        return None
    if attention_mask.ndim == 4:
        return attention_mask
    batch, seq_len = attention_mask.shape
    if encoder_hidden_states is not None:
        kv_len = encoder_hidden_states.shape[1]
    else:
        kv_len = seq_len
    dtype = embeds.dtype
    extended = attention_mask.reshape(batch, 1, 1, seq_len).astype(dtype)
    if extended.shape[-1] < kv_len:
        extended = mint.nn.functional.pad(extended, (0, kv_len - extended.shape[-1]), value=0.0)
    return (1.0 - extended) * -10000.0


def create_causal_mask(config, inputs_embeds, attention_mask, cache_position, past_key_values, **kwargs):
    if attention_mask is not None and attention_mask.ndim == 4:
        return attention_mask
    batch, q_len = inputs_embeds.shape[:2]
    past_len = past_key_values.get_seq_length(0) if past_key_values is not None else 0
    kv_len = past_len + q_len
    dtype = inputs_embeds.dtype
    i_idx = mint.arange(q_len, dtype=mindspore.int32).reshape(-1, 1)
    j_idx = mint.arange(kv_len, dtype=mindspore.int32).reshape(1, -1)
    causal = mint.where(
        j_idx <= past_len + i_idx,
        mint.zeros((q_len, kv_len), dtype=dtype),
        mint.full((q_len, kv_len), float("-inf"), dtype=dtype),
    )
    causal = causal.reshape(1, 1, q_len, kv_len).broadcast_to((batch, 1, q_len, kv_len))
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            extended = attention_mask.reshape(batch, 1, 1, -1).astype(dtype)
        else:
            extended = attention_mask
        if extended.shape[-1] < kv_len:
            extended = mint.nn.functional.pad(extended, (0, kv_len - extended.shape[-1]), value=0.0)
        padding_mask = (1.0 - extended) * -10000.0
        causal = causal + padding_mask
    return causal


def shift_tokens_right(input_ids, pad_token_id, decoder_start_token_id):
    shifted = mint.zeros(input_ids.shape, dtype=input_ids.dtype)
    shifted = mint.cat(
        [
            mint.full((input_ids.shape[0], 1), decoder_start_token_id, dtype=input_ids.dtype),
            input_ids[:, :-1],
        ],
        dim=1,
    )
    if pad_token_id is None:
        raise ValueError("pad_token_id has to be defined.")
    shifted = mint.where(shifted == -100, mint.full(shifted.shape, pad_token_id, dtype=shifted.dtype), shifted)
    return shifted


# ---------- Attention / Layers ----------
class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self):
        super().__init__()


class Unpack:
    pass


class TransformersKwargs:
    pass


def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=None, dropout=0.0, **kwargs):
    if scaling is None:
        scaling = query.shape[-1] ** -0.5
    attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights, dim=-1)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = mint.matmul(attn_weights, value)
    attn_output = attn_output.transpose(0, 2, 1, 3)
    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}

    def get_interface(self, impl_name, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()
ALL_ATTENTION_FUNCTIONS._impls["eager"] = eager_attention_forward


# ---------- Activations ----------
def gelu(x):
    coeff = (2.0 / 3.141592653589793) ** 0.5
    return 0.5 * x * (1.0 + mint.tanh(coeff * (x + 0.044715 * mint.pow(x, 3.0))))


def quick_gelu(x):
    return x * mint.sigmoid(1.702 * x)


def silu(x):
    return x * mint.sigmoid(x)


def relu(x):
    return mint.relu(x)


def selu(x):
    return mint.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu, "relu": relu, "silu": silu, "selu": selu,
    "gelu_new": gelu, "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
def is_torchdynamo_compiling():
    return False


def torch_compilable_check(*args, **kwargs):
    pass


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


class _Logger:
    _warned = set()
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def warning_once(self, msg, *a, **k):
        if msg not in self._warned:
            self._warned.add(msg)
    def error(self, *a, **k): pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()


class initialization:
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.normal(mean, std, size=tensor.shape).astype(tensor.dtype))

    @staticmethod
    def zeros_(tensor):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.zeros(tensor.shape, dtype=tensor.dtype))

    @staticmethod
    def ones_(tensor):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.ones(tensor.shape, dtype=tensor.dtype))

    @staticmethod
    def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
        if hasattr(tensor, "set_data"):
            tensor.set_data(mint.normal(mean, std, size=tensor.shape).astype(tensor.dtype))


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @property
    def dtype(self):
        params = list(self.get_parameters())
        return params[0].dtype if params else mint.float32

    def post_init(self, *args, **kwargs):
        pass

    def _init_weights(self, module):
        pass

    def resize_token_embeddings(self, new_num_tokens, pad_to_multiple_of=None, mean_resizing=True):
        model = getattr(self, "model", self)
        if hasattr(model, "get_input_embeddings"):
            return model.get_input_embeddings()
        raise NotImplementedError("resize_token_embeddings")


class GenerationMixin:
    pass
