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

import os
import json
import mindspore
from typing import Optional, Union, Dict, Any, List
from mindspore import Tensor
import mindspore.mint as mint


class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def save_pretrained(self, save_directory: Union[str, os.PathLike]):
        os.makedirs(save_directory, exist_ok=True)
        config_dict = self.__dict__.copy()
        config_dict.pop("kwargs", None)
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


class RopeParameters:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def __getitem__(self, key):
        return getattr(self, key)
    
    def __setitem__(self, key, value):
        setattr(self, key, value)
    
    def get(self, key, default=None):
        return getattr(self, key, default)
    
    def to_dict(self):
        return self.__dict__.copy()


class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class Cache:
    def __init__(self):
        self.key_cache = []
        self.value_cache = []

    def update(self, key_states, value_states, layer_idx, cache_kwargs):
        if len(self.key_cache) <= layer_idx:
            self.key_cache.append(key_states)
            self.value_cache.append(value_states)
        else:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        return key_states, value_states

    def get_seq_length(self):
        if not self.key_cache:
            return 0
        return self.key_cache[0].shape[-2]


class DynamicCache(Cache):
    def __init__(self, config=None):
        super().__init__()


class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer:
    def __init__(self):
        super().__init__()


class Unpack:
    pass


class TransformersKwargs:
    pass


# Activation functions
def gelu(x):
    return 0.5 * x * (1.0 + mint.tanh(mint.sqrt(mindspore.tensor(2.0 / mindspore.pi)) * (x + 0.044715 * mint.pow(x, 3.0))))

def silu(x):
    return x * mint.sigmoid(x)

def relu(x):
    return mint.relu(x)

def selu(x):
    return mint.selu(x)

ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu,
}


# Attention functions
def eager_attention_forward(
    module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Optional[Tensor] = None,
    scaling: float = 1.0,
    dropout: float = 0.0,
    **kwargs,
):
    """
    Eager implementation of attention forward pass.
    """
    batch_size, num_heads, seq_len_q, head_dim = query.shape
    _, _, seq_len_k, _ = key.shape

    # Scale query
    query = query * scaling

    # Compute attention scores
    attn_weights = mint.matmul(query, key.swapaxes(-2, -1))

    # Apply attention mask if provided
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    # Softmax and dropout
    attn_weights = mint.softmax(attn_weights, axis=-1, dtype=mindspore.float32).astype(query.dtype)
    attn_weights = mint.dropout(attn_weights, p=dropout, training=module.training)

    # Compute attention output
    attn_output = mint.matmul(attn_weights, value)

    return attn_output, attn_weights


ALL_ATTENTION_FUNCTIONS = {
    "eager": eager_attention_forward,
}


# Utility functions
def check_model_inputs(*args, **kwargs):
    pass

def maybe_autocast(device_type="cpu", enabled=True):
    return mindspore.amp.autocast(enabled=enabled) if device_type == "ascend" else mint.no_grad()

def can_return_tuple():
    return True

def is_torchdynamo_compiling():
    return False

def auto_docstring(func):
    return func


def create_causal_mask(**kwargs):
    """
    Create a causal mask for attention.
    """
    config = kwargs.get("config", None)
    input_embeds = kwargs.get("input_embeds", None)
    attention_mask = kwargs.get("attention_mask", None)
    cache_position = kwargs.get("cache_position", None)
    past_key_values = kwargs.get("past_key_values", None)
    position_ids = kwargs.get("position_ids", None)

    if input_embeds is not None:
        batch_size, seq_len, _ = input_embeds.shape
    else:
        return None

    # Create causal mask
    causal_mask = mint.triu(mint.full((seq_len, seq_len), mindspore.tensor(-float("inf"))), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)

    return causal_mask


# ROPE functions
def compute_default_rope_parameters(config, device=None, seq_len=None):
    """
    Compute default rope parameters.
    """
    base = config.rope_parameters["rope_theta"]
    partial_rotary_factor = config.rope_parameters.get("partial_rotary_factor", 1.0)
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    dim = int(head_dim * partial_rotary_factor)

    attention_factor = 1.0

    # Compute the inverse frequencies
    inv_freq = 1.0 / (
        base ** (mint.arange(0, dim, 2, dtype=mindspore.int64).to(device=device, dtype=mindspore.float32) / dim)
    )
    return inv_freq, attention_factor


ROPE_INIT_FUNCTIONS = {
    "default": compute_default_rope_parameters,
}

def dynamic_rope_update(func):
    return func


def rotate_half(x):
    """
    Rotates half the hidden dims of the input.
    """
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return mint.cat((-x2, x1), axis=-1)
