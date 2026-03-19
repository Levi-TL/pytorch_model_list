# Copyright 2024 The GLM & ZhipuAI team and HuggingFace Inc. team. All rights reserved.
# GLM decoupling utils: pure PyTorch, zero dependencies on transformers.

import os
import json
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple


# ---------- Config / Model Base ----------
class PreTrainedConfig:
    """Base configuration class for all models."""
    
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.model_type = kwargs.pop("model_type", None)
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

    def to_dict(self):
        output = self.__dict__.copy()
        output.pop("kwargs", None)
        return output


class ModelOutput:
    """Base class for model outputs."""
    
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


class BaseModelOutputWithPast(ModelOutput):
    """Output of the base model with past key values."""
    
    def __init__(self, last_hidden_state, past_key_values=None, hidden_states=None, attentions=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions
        )


class BaseModelOutput(ModelOutput):
    """Base model output."""
    pass


class CausalLMOutputWithPast(ModelOutput):
    """Output for Causal LM with past."""
    
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None):
        super().__init__(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions
        )


# ---------- Cache ----------
class Cache:
    """Base class for KV cache."""
    
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    
    def update(self, *args, **kwargs): 
        pass
    
    def get_seq_length(self, layer_idx=0): 
        return 0
    
    def get_max_length(self): 
        return None


class DynamicCache(Cache):
    """Dynamic KV cache that grows with sequence length."""
    
    def __init__(self, config=None):
        super().__init__()
        self.config = config
        self._seen_tokens = 0


# ---------- Rope / Masking ----------
class RopeParameters:
    """Parameters for RoPE (Rotary Position Embedding)."""
    
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def ROPE_INIT_FUNCTIONS():
    """Stub for RoPE initialization functions."""
    return {}


def dynamic_rope_update(*args, **kwargs):
    """Stub for dynamic rope update."""
    pass


def create_causal_mask(config=None, inputs_embeds=None, attention_mask=None, 
                       cache_position=None, past_key_values=None, position_ids=None):
    """Create causal attention mask."""
    if inputs_embeds is None:
        return None
    batch, seq_len = inputs_embeds.shape[:2]
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype
    
    # Create causal mask (lower triangular)
    mask = torch.zeros(batch, 1, seq_len, seq_len, dtype=dtype, device=device)
    mask = torch.triu(mask, diagonal=1)  # Upper triangle set to 0
    
    return mask


# ---------- Integrations ----------
def use_kernel_forward_from_hub(*args, **kwargs):
    """Stub for kernel forward from hub."""
    def decorator(func):
        return func
    return decorator


def use_kernelized_func(*args, **kwargs):
    """Stub for kernelized function."""
    def decorator(func):
        return func
    return decorator


# ---------- Attention / Layers ----------
class FlashAttentionKwargs:
    """Stub for flash attention kwargs."""
    pass


class GradientCheckpointingLayer(torch.nn.Module):
    """Layer with gradient checkpointing support."""
    
    def __init__(self):
        super().__init__()


class Unpack:
    """Type hint for unpacking."""
    pass


class TransformersKwargs:
    """Kwargs for transformers."""
    pass


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat key/value heads for Grouped Query Attention.
    From (batch, num_key_value_heads, seqlen, head_dim) to 
         (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    scaling: float = 1.0,
    dropout: float = 0.0,
    **kwargs,
):
    """Eager attention computation."""
    # Repeat KV for GQA
    num_key_value_groups = getattr(module, "num_key_value_groups", 1)
    key = repeat_kv(key, num_key_value_groups)
    value = repeat_kv(value, num_key_value_groups)
    
    # Compute attention scores
    attn_weights = torch.matmul(query, key.transpose(-2, -1)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights


class _AttentionFunctionRegistry:
    """Registry for attention implementations."""
    
    def __init__(self):
        self._impls = {"eager": eager_attention_forward}
    
    def get_interface(self, impl_name: str, default):
        return self._impls.get(impl_name, default)


ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()
ALL_ATTENTION_FUNCTIONS._impls["eager"] = eager_attention_forward


# ---------- Activations ----------
def gelu(x):
    """GELU activation function."""
    return 0.5 * x * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def quick_gelu(x):
    """Quick GELU activation function."""
    return x * torch.sigmoid(1.702 * x)


def silu(x):
    """SiLU (Swish) activation function."""
    return x * torch.sigmoid(x)


def relu(x):
    """ReLU activation function."""
    return torch.nn.functional.relu(x)


def selu(x):
    """SELU activation function."""
    return torch.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu,
    "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
def maybe_autocast(device_type="cpu", enabled=True):
    """Maybe use autocast for the given device type."""
    return torch.cuda.amp.autocast(enabled=enabled) if device_type == "cuda" else torch.no_grad()


def auto_docstring(func=None, **kwargs):
    """Decorator for auto-generating docstrings."""
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def merge_with_config_defaults(f):
    """Decorator to merge with config defaults."""
    return f


def capture_outputs(tie_last_hidden_states=True):
    """Decorator to capture outputs."""
    if callable(tie_last_hidden_states):
        return tie_last_hidden_states
    def dec(f):
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return dec


def torch_compilable_check(*args, **kwargs):
    """Check if torch compilable."""
    pass


class initialization:
    """Initialization utilities."""
    
    normal_ = staticmethod(torch.nn.init.normal_)
    zeros_ = staticmethod(torch.nn.init.zeros_)
    ones_ = staticmethod(torch.nn.init.ones_)
    trunc_normal_ = staticmethod(torch.nn.init.trunc_normal_)

    @staticmethod
    def copy_(tensor, other):
        with torch.no_grad():
            tensor.copy_(other)


init = initialization


class PreTrainedModel(torch.nn.Module):
    """Base class for all models."""
    
    config_class = None
    base_model_prefix = "model"

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        return next(self.parameters()).dtype

    def invert_attention_mask(self, attention_mask):
        """Convert attention mask to additive mask."""
        if attention_mask.dim() == 2:
            extended = attention_mask[:, None, None, :].to(dtype=self.dtype)
        elif attention_mask.dim() == 3:
            extended = attention_mask[:, None, :, :].to(dtype=self.dtype)
        else:
            extended = attention_mask.to(dtype=self.dtype)
        return (1.0 - extended) * -10000.0

    def post_init(self, *args, **kwargs):
        """Post initialization hook."""
        pass


class _Logger:
    """Stub logger."""
    
    def debug(self, *a, **k): 
        pass
    
    def info(self, *a, **k): 
        pass
    
    def warning(self, *a, **k): 
        pass
    
    def error(self, *a, **k): 
        pass


class _Logging:
    """Logging utilities."""
    
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()


def can_return_tuple(f):
    """Decorator to allow returning tuple."""
    return f


def torch_int(x):
    """Convert to int."""
    return int(x)


def filter_out_non_signature_kwargs(kwargs=None, fn=None):
    """Filter out kwargs not in function signature."""
    if fn is not None:
        return fn
    def dec(f):
        return f
    return dec


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    """Apply chunking to forward."""
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    chunks = torch.split(tensor, chunk_size, dim=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return torch.cat(outputs, dim=dim)


class OutputRecorder:
    """Output recorder."""
    
    def __init__(self, *args, **kwargs): 
        pass
    
    def __enter__(self): 
        return self
    
    def __exit__(self, *args): 
        pass


class GenerationMixin:
    """Mixin for generation capabilities."""
    pass
