# MindSpore utils for decoupled models

import os
import json
from typing import Optional, Union, Dict, Any, List, Tuple

import mindspore
from mindspore import nn
import mindspore.mint as mint
import numpy as np

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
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
    pass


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
    pass


class EncoderDecoderCache(Cache):
    """Stub for encoder-decoder models (e.g. BERT as decoder)."""
    self_attention_cache = None


# ---------- Rope / Masking ----------
class RopeParameters:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def ROPE_INIT_FUNCTIONS(): pass


def dynamic_rope_update(*args, **kwargs): pass


def create_causal_mask(attention_mask, dtype, past_length=0):
    batch, seq_len = attention_mask.shape
    mask = mint.zeros((batch, 1, seq_len, seq_len + past_length), dtype=dtype)
    return mask


def create_bidirectional_mask(attention_mask, dtype):
    """Create bidirectional attention mask (e.g. for BERT encoder)."""
    batch, seq_len = attention_mask.shape
    mask = mint.zeros((batch, 1, seq_len, seq_len), dtype=dtype)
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
    pass


class TransformersKwargs:
    pass


def eager_attention_forward(module, query, key, value, attention_mask=None, scaling=1.0, dropout=0.0, **kwargs):
    attn_weights = mint.matmul(query, key.transpose(-1, -2)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    attn_weights = mint.nn.functional.softmax(attn_weights, dim=-1, dtype=mindspore.float32).to(query.dtype)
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
    return mint.nn.functional.relu(x)


def selu(x):
    return mint.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu, "relu": relu, "silu": silu, "selu": selu,
    "gelu_new": gelu, "quick_gelu": quick_gelu,
}


# ---------- Utils ----------
def maybe_autocast(device_type="cpu", enabled=True):
    return mindspore.amp.auto_mixed_precision(enabled=enabled)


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


def mindspore_compilable_check(*args, **kwargs): pass


class initialization:
    """Initialization helper class for MindSpore"""
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        tensor.set_data(mindspore.ops.randn(tensor.shape) * std + mean)
        return tensor

    @staticmethod
    def zeros_(tensor):
        tensor.set_data(mindspore.ops.zeros(tensor.shape, dtype=tensor.dtype))
        return tensor

    @staticmethod
    def ones_(tensor):
        tensor.set_data(mindspore.ops.ones(tensor.shape, dtype=tensor.dtype))
        return tensor

    @staticmethod
    def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2, b=2):
        # Simplified truncated normal - use normal for now
        tensor.set_data(mindspore.ops.randn(tensor.shape) * std + mean)
        return tensor

    @staticmethod
    def copy_(tensor, other):
        tensor.set_data(mindspore.Tensor(other.asnumpy()))
        return tensor


init = initialization


class PreTrainedModel(nn.Cell):
    config_class = None

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    @property
    def dtype(self):
        # Get dtype from first parameter
        for param in self.get_parameters():
            return param.dtype
        return mindspore.float32

    def invert_attention_mask(self, attention_mask):
        if attention_mask.ndim == 2:
            extended = attention_mask[:, None, None, :].to(dtype=self.dtype)
        elif attention_mask.ndim == 3:
            extended = attention_mask[:, None, :, :].to(dtype=self.dtype)
        else:
            extended = attention_mask.to(dtype=self.dtype)
        return (1.0 - extended) * -10000.0

    def post_init(self, *args, **kwargs):
        pass


class _Logger:
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def error(self, *a, **k): pass


class _Logging:
    @staticmethod
    def get_logger(name):
        return _Logger()


logging = _Logging()


def can_return_tuple(f):
    return f


def mindspore_int(x):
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
    chunks = mint.split(tensor, chunk_size, dim=dim)
    outputs = [forward_fn(chunk, *input_tensors[1:]) for chunk in chunks]
    return mint.cat(outputs, dim=dim)


class OutputRecorder:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass


class GenerationMixin:
    pass


# ---------- Processing / Image stubs ----------
class BatchFeature(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)


TensorType = str
is_mindspore_available = True


class ImageInput:
    pass


class TextInput:
    pass


class PreTokenizedInput:
    pass


class VideoInput:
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


def make_flat_list_of_images(images): return images


# ---------- Auto stubs ----------
class AutoConfig:
    """Stub for AutoConfig"""
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        pass


class AutoModel:
    """Stub for AutoModel"""
    @classmethod
    def from_config(cls, config, **kwargs):
        # Return a simple stub model
        return DummyAutoModel(config)


class DummyAutoModel(nn.Cell):
    """Dummy AutoModel for decoupling"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        # Create dummy embeddings
        vocab_size = getattr(config, 'vocab_size', 256000)
        hidden_size = getattr(config, 'hidden_size', 4096)
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        # Create dummy encoder
        self.encoder = mint.nn.Linear(hidden_size, hidden_size, bias=True)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def construct(self, *args, **kwargs):
        # Return dummy output
        hidden_size = getattr(self.config, 'hidden_size', 4096)
        batch_size = 2
        seq_length = 16
        return DummyModelOutput(
            last_hidden_state=mint.randn((batch_size, seq_length, hidden_size)),
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )


class DummyModelOutput:
    def __init__(self, last_hidden_state, past_key_values, hidden_states, attentions):
        self.last_hidden_state = last_hidden_state
        self.past_key_values = past_key_values
        self.hidden_states = hidden_states
        self.attentions = attentions


# CONFIG_MAPPING stub
class ConfigMapping:
    """Stub for CONFIG_MAPPING"""
    def __getitem__(self, key):
        # Return a simple config class
        return SimpleConfig

    def get(self, key, default=None):
        return SimpleConfig if key in self._configs else default

    def __contains__(self, key):
        return key in self._configs

    def __init__(self):
        self._configs = {
            "siglip_vision_model": SimpleSiglipVisionConfig,
            "cohere2": SimpleCohere2Config,
        }

    def __call__(self, key):
        return self._configs.get(key, SimpleConfig)


class SimpleConfig:
    """Simple config for stub"""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


class SimpleSiglipVisionConfig:
    """Simple Siglip vision config"""
    def __init__(self, **kwargs):
        self.hidden_size = kwargs.get('hidden_size', 1152)
        self.intermediate_size = kwargs.get('intermediate_size', 4304)
        self.patch_size = kwargs.get('patch_size', 14)
        self.image_size = kwargs.get('image_size', 384)
        self.num_hidden_layers = kwargs.get('num_hidden_layers', 26)
        self.num_attention_heads = kwargs.get('num_attention_heads', 14)
        self.vision_use_head = kwargs.get('vision_use_head', False)


class SimpleCohere2Config:
    """Simple Cohere2 config"""
    def __init__(self, **kwargs):
        self.hidden_size = kwargs.get('hidden_size', 4096)
        self.vocab_size = kwargs.get('vocab_size', 256000)
        self.num_hidden_layers = kwargs.get('num_hidden_layers', 32)


CONFIG_MAPPING = ConfigMapping()


# MultiModalData stub
class MultiModalData:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


# Tensor type alias for MindSpore
Tensor = mindspore.Tensor
