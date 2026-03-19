# MindSpore utils for audioflamingo3

import os
import json
import math
import numpy as np
import mindspore
from mindspore import nn, mint, Tensor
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
    def __init__(self, last_hidden_state, past_key_values=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutput(ModelOutput):
    pass


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions


class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.pooler_output = pooler_output
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, cross_attentions=None):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions
        self.cross_attentions = cross_attentions


class CausalLMOutputWithPast(ModelOutput):
    def __init__(self, loss=None, logits=None, past_key_values=None, hidden_states=None, attentions=None):
        self.loss = loss
        self.logits = logits
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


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
        self.is_updated = {}

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx >= len(self.layers):
            self.layers.append({"keys": key_states, "values": value_states})
        else:
            self.layers[layer_idx]["keys"] = mint.cat([self.layers[layer_idx]["keys"], key_states], dim=-2)
            self.layers[layer_idx]["values"] = mint.cat([self.layers[layer_idx]["values"], value_states], dim=-2)
        return key_states, value_states


class EncoderDecoderCache(Cache):
    """Stub for encoder-decoder models (e.g. BERT as decoder)."""
    def __init__(self):
        self.self_attention_cache = None
        self.cross_attention_cache = None
        self.is_updated = {}

    def update(self, *args, **kwargs):
        pass


# ---------- Rope / Masking ----------
class RopeParameters:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def ROPE_INIT_FUNCTIONS(): pass


def dynamic_rope_update(*args, **kwargs): pass


def create_causal_mask(attention_mask, dtype, device, past_length=0):
    batch, seq_len = attention_mask.shape
    mask = mint.zeros((batch, 1, seq_len, seq_len + past_length), dtype=dtype)
    return mask


def create_bidirectional_mask(config, inputs_embeds=None, attention_mask=None, dtype=None, **kwargs):
    """Create bidirectional attention mask (e.g. for BERT encoder)."""
    if attention_mask is None:
        return None
    if dtype is None:
        dtype = mindspore.float32
    batch, seq_len = attention_mask.shape
    mask = mint.zeros((batch, 1, seq_len, seq_len), dtype=dtype)
    # Apply mask: set padded positions to large negative value
    # Convert attention_mask to float to avoid bool subtraction error
    attention_mask_float = attention_mask.unsqueeze(1).unsqueeze(2).astype(mindspore.float32)
    mask = mask + (1.0 - attention_mask_float) * -10000.0
    return mask


# ---------- Integrations ----------
def use_kernel_forward_from_hub(*args, **kwargs): pass


def use_kernelized_func(*args, **kwargs): pass


# ---------- Attention / Layers ----------
class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer(nn.Cell):
    def __init__(self): super().__init__()


class Unpack:
    """Type unpacking helper."""
    def __class_getitem__(cls, item):
        return item


class TransformersKwargs:
    pass


def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    attn_weights = mint.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.softmax(attn_weights, axis=-1).astype(query.dtype)
    attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = mint.matmul(attn_weights, value)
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
    return 0.5 * x * (1.0 + mint.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * mint.pow(x, 3.0))))


def quick_gelu(x):
    return x * mint.sigmoid(1.702 * x)


def silu(x):
    return x * mint.sigmoid(x)


def relu(x):
    return mint.relu(x)


def selu(x):
    return mint.nn.functional.selu(x)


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
    return mindspore.amp.auto_mixed_precision(enabled=enabled) if enabled else None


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
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        tensor.set_data(mint.normal(tensor.shape, mean, std))
        return tensor

    @staticmethod
    def zeros_(tensor):
        tensor.set_data(mint.zeros_like(tensor))
        return tensor

    @staticmethod
    def ones_(tensor):
        tensor.set_data(mint.ones_like(tensor))
        return tensor

    @staticmethod
    def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
        # Simplified trunc normal - use normal as approximation
        tensor.set_data(mint.normal(tensor.shape, mean, std))
        return tensor

    @staticmethod
    def copy_(tensor, other):
        tensor.set_data(other)


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None
    base_model_prefix = "model"
    input_modalities = ("text",)
    supports_gradient_checkpointing = False
    _no_split_modules = []
    _skip_keys_device_placement = None
    _supports_flash_attn = False
    _supports_sdpa = False

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        params = list(self.get_parameters())
        if len(params) > 0:
            return params[0].dtype
        return mindspore.float32

    def invert_attention_mask(self, attention_mask):
        if attention_mask.ndim == 2:
            extended = attention_mask[:, None, None, :].astype(self.dtype)
        elif attention_mask.ndim == 3:
            extended = attention_mask[:, None, :, :].astype(self.dtype)
        else:
            extended = attention_mask.astype(self.dtype)
        return (1.0 - extended) * -10000.0

    def post_init(self, *args, **kwargs):
        self.init_weights()

    def init_weights(self):
        """Initialize weights."""
        for name, param in self.parameters_and_names():
            if 'bias' in name:
                param.set_data(mint.zeros_like(param))
            elif 'weight' in name:
                if isinstance(self.cells_and_names(), nn.LayerNorm):
                    param.set_data(mint.ones_like(param))
                else:
                    param.set_data(mint.normal(param.shape, 0.0, 0.02))

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}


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
    chunks = mint.split(tensor, chunk_size, axis=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return mint.cat(outputs, axis=dim)


class OutputRecorder:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass


class GenerationMixin:
    """Stub for generation mixin."""
    def generate(self, *args, **kwargs):
        raise NotImplementedError("Generation not supported in decoupled version")

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}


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
    pass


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
    """Convert audio input to list of audio arrays."""
    if isinstance(audio, np.ndarray):
        return [audio]
    elif isinstance(audio, list):
        return audio
    return [audio]


# ---------- Auto stubs ----------
class AutoConfig:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        raise NotImplementedError("AutoConfig not available in decoupled mode")


class AutoModel:
    @classmethod
    def from_config(cls, config, **kwargs):
        # For audioflamingo3, audio_tower is the encoder
        if hasattr(config, 'model_type') and 'audioflamingo3_encoder' in config.model_type:
            from .modeling_audioflamingo3 import AudioFlamingo3Encoder
            return AudioFlamingo3Encoder(config)
        raise NotImplementedError("AutoModel only supports audioflamingo3_encoder in decoupled mode")


class AutoModelForCausalLM:
    @classmethod
    def from_config(cls, config, **kwargs):
        # For audioflamingo3, language_model would be Qwen2, but we stub it
        raise NotImplementedError("AutoModelForCausalLM requires Qwen2 which is not available in decoupled mode")


class CONFIG_MAPPING:
    """Stub config mapping for audioflamingo3."""
    @classmethod
    def get(cls, model_type, default=None):
        if model_type == "audioflamingo3_encoder":
            from .configuration_audioflamingo3 import AudioFlamingo3EncoderConfig
            return AudioFlamingo3EncoderConfig
        return default

    def __getitem__(self, model_type):
        return self.get(model_type)


# Aliases
ConfigMixin = PretrainedConfig
ModelMixin = PreTrainedModel
