# 解耦用工具：纯 PyTorch，零依赖 transformers。

import os
import json
import math
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple, Callable
from collections.abc import Callable as CallableABC

# ---------- Config / Model Base ----------
class PretrainedConfig:
    model_type = ""
    attribute_map = {}

    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        self.kwargs = kwargs
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __getattr__(self, name):
        """Support attribute_map for backward compatibility."""
        # Reverse lookup: if name is a key in attribute_map, get the mapped value
        for key, mapped_name in self.attribute_map.items():
            if key == name:
                if hasattr(self, mapped_name):
                    return getattr(self, mapped_name)
        # Forward lookup: if name is a value in attribute_map, get the key
        for key, mapped_name in self.attribute_map.items():
            if mapped_name == name:
                if hasattr(self, key):
                    return getattr(self, key)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")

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


class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions
        )


class BaseModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, hidden_states=None, attentions=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            hidden_states=hidden_states,
            attentions=attentions
        )


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=hidden_states,
            attentions=attentions
        )


class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None, cross_attentions=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=hidden_states,
            attentions=attentions,
            cross_attentions=cross_attentions
        )


class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, cross_attentions=None):
        super().__init__(
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            cross_attentions=cross_attentions
        )


class CausalLMOutputWithPast(ModelOutput):
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None):
        super().__init__(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions
        )


class Seq2SeqLMOutput(ModelOutput):
    pass


class CausalLMOutputWithCrossAttentions(ModelOutput):
    pass


class MaskedLMOutput(ModelOutput):
    pass


class MultipleChoiceModelOutput(ModelOutput):
    pass


class NextSentencePredictorOutput(ModelOutput):
    pass


class QuestionAnsweringModelOutput(ModelOutput):
    pass


class SequenceClassifierOutput(ModelOutput):
    pass


class TokenClassifierOutput(ModelOutput):
    pass


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)
    def update(self, *args, **kwargs): pass
    def get_seq_length(self, layer_idx=0): return 0
    def get_max_length(self): return None


class DynamicCache(Cache):
    def __init__(self):
        super().__init__()
        self.layers = []


class EncoderDecoderCache(Cache):
    """Stub for encoder-decoder models (e.g. BERT as decoder)."""
    def __init__(self):
        super().__init__()
        self.self_attention_cache = None
        self.cross_attention_cache = None
        self.is_updated = {}


class CacheLayer:
    def __init__(self):
        self.keys = None
        self.values = None


# ---------- Rope / Masking ----------
class RopeParameters:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def ROPE_INIT_FUNCTIONS(): pass


def dynamic_rope_update(*args, **kwargs): pass


def create_causal_mask(attention_mask, dtype, device, past_length=0):
    batch, seq_len = attention_mask.shape
    mask = torch.zeros(batch, 1, seq_len, seq_len + past_length, dtype=dtype, device=device)
    return mask


def create_bidirectional_mask(config, inputs_embeds=None, attention_mask=None, dtype=None, device=None):
    """Create bidirectional attention mask (e.g. for BERT encoder)."""
    if attention_mask is None:
        return None
    if dtype is None:
        dtype = inputs_embeds.dtype if inputs_embeds is not None else torch.float32
    if device is None:
        device = inputs_embeds.device if inputs_embeds is not None else attention_mask.device
    batch, seq_len = attention_mask.shape
    mask = torch.zeros(batch, 1, seq_len, seq_len, dtype=dtype, device=device)
    # Apply mask: set padded positions to large negative value
    # Convert attention_mask to float to avoid bool subtraction error
    attention_mask_float = attention_mask.unsqueeze(1).unsqueeze(2).float()
    mask = mask + (1.0 - attention_mask_float) * -10000.0
    return mask


# ---------- Integrations ----------
def use_kernel_forward_from_hub(*args, **kwargs): pass


def use_kernelized_func(*args, **kwargs): pass


# ---------- Attention / Layers ----------
class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self): super().__init__()


class Unpack:
    """Type unpacking helper."""
    def __class_getitem__(cls, item):
        return item


class TransformersKwargs:
    pass


def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    attn_weights = torch.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value)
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
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


def silu(x):
    return x * torch.sigmoid(x)


def relu(x):
    return torch.nn.functional.relu(x)


def selu(x):
    return torch.nn.functional.selu(x)


def gelu_new(x):
    return gelu(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
    "silu": silu,
    "selu": selu,
    "gelu_new": gelu_new,
    "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
def maybe_autocast(device_type="cpu", enabled=True):
    return torch.cuda.amp.autocast(enabled=enabled) if device_type == "cuda" else torch.no_grad()


def auto_docstring(func=None, **kwargs):
    if func is not None:
        return func
    def dec(f):
        return f
    return dec


def merge_with_config_defaults(f):
    return f


def capture_outputs(tie_last_hidden_states=True):
    if callable(tie_last_hidden_states):
        return tie_last_hidden_states
    def dec(f):
        def wrapper(*args, **kwargs):
            return f(*args, **kwargs)
        return wrapper
    return dec


def torch_compilable_check(*args, **kwargs): pass


class initialization:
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
    config_class = None
    base_model_prefix = "model"
    supports_gradient_checkpointing = False
    _no_split_modules = []
    _skip_keys_device_placement = None
    _supports_flash_attn = False
    _supports_sdpa = False
    input_modalities = ("text",)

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
        if attention_mask.dim() == 2:
            extended = attention_mask[:, None, None, :].to(dtype=self.dtype)
        elif attention_mask.dim() == 3:
            extended = attention_mask[:, None, :, :].to(dtype=self.dtype)
        else:
            extended = attention_mask.to(dtype=self.dtype)
        return (1.0 - extended) * -10000.0

    def post_init(self, *args, **kwargs):
        self._init_weights()

    def _init_weights(self):
        pass

    def get_input_embeddings(self):
        return None

    def set_input_embeddings(self, value):
        pass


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


def can_return_tuple(f):
    return f


def torch_int(x):
    return int(x)


def filter_out_non_signature_kwargs(kwargs=None, fn=None):
    if fn is not None:
        return fn
    def dec(f):
        return f
    return dec


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    """Chunk forward along chunk_dim if chunk_size > 0."""
    if chunk_size <= 0 or input_tensors[0].shape[chunk_dim] <= chunk_size:
        return forward_fn(*input_tensors)
    tensor = input_tensors[0]
    dim = chunk_dim
    chunks = torch.split(tensor, chunk_size, dim=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return torch.cat(outputs, dim=dim)


class OutputRecorder:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass


class GenerationMixin:
    def generate(self, *args, **kwargs):
        raise NotImplementedError("GenerationMixin.generate is not implemented in decoupled version")

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return kwargs


# ---------- Processing / Image stubs ----------
class BatchFeature(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


TensorType = str
is_torch_available = True


class ImageInput:
    pass


class TextInput:
    pass


class PreTokenizedInput:
    pass


class VideoInput:
    pass


class AudioInput:
    pass


class ImagesKwargs:
    pass


class ProcessingKwargs:
    pass


class ProcessorMixin:
    def __init__(self, *args, **kwargs):
        pass

    def _merge_kwargs(self, kwargs_class, tokenizer_init_kwargs=None, **kwargs):
        return kwargs


class BaseImageProcessor:
    pass


class BaseImageProcessorFast:
    pass


def convert_to_rgb(image): return image


def resize(image, size, **kwargs): return image


def to_channel_dimension_format(image, channel_dim): return image


def group_images_by_shape(images): return images


def reorder_images(images): return images


def make_list_of_audio(audio):
    """Convert audio input to a list of audio arrays."""
    if audio is None:
        return []
    if isinstance(audio, np.ndarray):
        return [audio]
    if isinstance(audio, list):
        return audio
    if isinstance(audio, torch.Tensor):
        return [audio.detach().cpu().numpy()]
    return [audio]


# ---------- Auto stubs ----------
class AutoModel:
    @staticmethod
    def from_config(config):
        # Stub - returns a simple model wrapper
        return AutoModelWrapper(config)


class AutoModelForCausalLM:
    @staticmethod
    def from_config(config):
        # Stub - returns a simple model wrapper
        return AutoModelForCausalLMWrapper(config)


class AutoConfig:
    @staticmethod
    def from_pretrained(name_or_path, **kwargs):
        # Return a simple config stub
        return PretrainedConfig(**kwargs)


class AutoModelWrapper:
    """Stub wrapper for AutoModel."""
    def __init__(self, config):
        self.config = config

    def __call__(self, *args, **kwargs):
        # Return dummy output
        batch_size = 1
        seq_len = 10
        hidden_size = getattr(self.config, 'hidden_size', 1280)
        return BaseModelOutputWithPooling(
            last_hidden_state=torch.randn(batch_size, seq_len, hidden_size),
            pooler_output=torch.randn(batch_size, seq_len, hidden_size)
        )


class AutoModelForCausalLMWrapper:
    """Stub wrapper for AutoModelForCausalLM."""
    def __init__(self, config):
        self.config = config

    def __call__(self, *args, **kwargs):
        # Return dummy output
        batch_size = 1
        seq_len = 10
        vocab_size = getattr(self.config, 'vocab_size', 32000)
        hidden_size = getattr(self.config, 'hidden_size', 4096)
        return CausalLMOutputWithPast(
            logits=torch.randn(batch_size, seq_len, vocab_size),
            past_key_values=None
        )

    def get_input_embeddings(self):
        return torch.nn.Embedding(32000, 4096)

    def set_input_embeddings(self, value):
        pass

    def get_output_embeddings(self):
        return torch.nn.Linear(4096, 32000)

    def set_output_embeddings(self, new_embeddings):
        pass

    def set_decoder(self, decoder):
        pass

    def get_decoder(self):
        return None


class CONFIG_MAPPING:
    """Stub for CONFIG_MAPPING."""
    @staticmethod
    def get(model_type, default=None):
        return PretrainedConfig

    @classmethod
    def __getitem__(cls, model_type):
        if model_type == "audioflamingo3_encoder":
            # Will be replaced with actual config class
            return PretrainedConfig
        elif model_type == "qwen2":
            return PretrainedConfig
        return PretrainedConfig


# ---------- Utils for generation ----------
def get_default_stopping_criteria():
    return []


def generation_utils_setup(*args, **kwargs): pass


# Additional model stubs for AutoConfig
class Qwen2Config(PretrainedConfig):
    model_type = "qwen2"

    def __init__(self, vocab_size=32000, hidden_size=4096, num_hidden_layers=32, num_attention_heads=32,
                 intermediate_size=11008, hidden_act="silu", max_position_embeddings=32768,
                 initializer_range=0.02, rms_norm_eps=1e-6, use_cache=True, tie_word_embeddings=False,
                 rope_theta=10000.0, use_sliding_window=False, sliding_window=4096, max_window_layers=28,
                 attention_dropout=0.0, **kwargs):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.use_sliding_window = use_sliding_window
        self.sliding_window = sliding_window
        self.max_window_layers = max_window_layers
        self.attention_dropout = attention_dropout
