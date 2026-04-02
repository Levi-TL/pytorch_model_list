# 解耦用工具：纯 PyTorch，零依赖 transformers。
# 由 DecoupleAgent 复制到各模型 decoupling_code/utils.py。

import os
import json
import torch
import numpy as np
from typing import Optional, Union, Dict, Any, List, Tuple

# ---------- Config / Model Base ----------
class PreTrainedConfig:
    def __init__(self, **kwargs):
        self.tie_word_embeddings = kwargs.pop("tie_word_embeddings", False)
        self._attn_implementation = kwargs.pop("_attn_implementation", "eager")
        # Common optional keys referenced by many modeling files after decoupling
        self.chunk_size_feed_forward = kwargs.pop("chunk_size_feed_forward", 0)
        self.output_attentions = kwargs.pop("output_attentions", False)
        self.output_hidden_states = kwargs.pop("output_hidden_states", False)
        self.use_return_dict = kwargs.pop("use_return_dict", True)
        self.num_labels = kwargs.pop("num_labels", 2)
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


class BackboneConfigMixin:
    pass


class _ConfigMapping(dict):
    """Lightweight fallback mapping for model_type -> config constructor."""

    def __missing__(self, key):
        def _factory(**kwargs):
            kwargs.setdefault("model_type", key)
            return PreTrainedConfig(**kwargs)

        self[key] = _factory
        return _factory


CONFIG_MAPPING = _ConfigMapping()


class AutoConfig:
    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        model_type = kwargs.pop("model_type", "auto")
        return CONFIG_MAPPING[model_type](**kwargs)

    @classmethod
    def from_config(cls, config):
        return config


class _AutoModelStub(torch.nn.Module):
    """Generic placeholder model used by decoupled imports."""

    def __init__(self, config=None):
        super().__init__()
        self.config = config or PreTrainedConfig()
        hidden = getattr(self.config, "hidden_size", 32)
        vocab = getattr(self.config, "vocab_size", max(hidden, 32))
        self.embed_tokens = torch.nn.Embedding(vocab, hidden)
        self.proj = torch.nn.Linear(hidden, hidden)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(self, *args, **kwargs):
        class _Output:
            pass

        out = _Output()
        out.last_hidden_state = torch.zeros(1, 1, getattr(self.config, "hidden_size", 32))
        out.hidden_states = None
        out.attentions = None
        out.past_key_values = None
        out.pooler_output = out.last_hidden_state
        return out


class AutoModel:
    @classmethod
    def from_config(cls, config):
        return _AutoModelStub(config=config)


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
    pass


class CLIPModelOutput(ModelOutput):
    def __init__(self, loss=None, logits_per_image=None, logits_per_text=None, text_embeds=None, image_embeds=None):
        self.loss = loss
        self.logits_per_image = logits_per_image
        self.logits_per_text = logits_per_text
        self.text_embeds = text_embeds
        self.image_embeds = image_embeds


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


def create_causal_mask(attention_mask, dtype, device, past_length=0):
    batch, seq_len = attention_mask.shape
    mask = torch.zeros(batch, 1, seq_len, seq_len + past_length, dtype=dtype, device=device)
    return mask


def create_bidirectional_mask(attention_mask, dtype, device):
    """Create bidirectional attention mask (e.g. for BERT encoder)."""
    batch, seq_len = attention_mask.shape
    mask = torch.zeros(batch, 1, seq_len, seq_len, dtype=dtype, device=device)
    return mask


# ---------- Integrations ----------
def use_kernel_forward_from_hub(*args, **kwargs):
    def _decorator(obj):
        return obj
    return _decorator


def use_kernelized_func(*args, **kwargs):
    def _decorator(obj):
        return obj
    return _decorator


# ---------- Attention / Layers ----------
class FlashAttentionKwargs:
    pass


class GradientCheckpointingLayer(torch.nn.Module):
    def __init__(self): super().__init__()


class Unpack:
    @classmethod
    def __class_getitem__(cls, item):
        return cls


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
    return 0.5 * x * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def quick_gelu(x):
    return x * torch.sigmoid(1.702 * x)


def silu(x):
    return x * torch.sigmoid(x)


def relu(x):
    return torch.nn.functional.relu(x)


def selu(x):
    return torch.nn.functional.selu(x)


ACT2FN = {
    "gelu": gelu, "relu": relu, "silu": silu, "selu": selu,
    "gelu_new": gelu, "quick_gelu": quick_gelu,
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


def add_start_docstrings(*args, **kwargs):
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


def deprecate_kwarg(*args, **kwargs):
    def dec(f):
        return f
    return dec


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


def lazy_load_kernel(*args, **kwargs):
    return None


def resolve_internal_import(*args, **kwargs):
    return None


def is_torchdynamo_compiling():
    return False


class OutputRecorder:
    def __init__(self, *args, **kwargs): pass
    def __enter__(self): return self
    def __exit__(self, *args): pass


class GenerationMixin:
    pass


class GenerationConfig:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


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


def __getattr__(name):
    """
    动态兜底常见 transformers 输出类，避免模型导入阶段因缺少 *Output 类型失败。
    """
    if name.endswith("Output"):
        cls = type(name, (ModelOutput,), {})
        globals()[name] = cls
        return cls
    if name.endswith("Processor") or name.endswith("GenerationConfig"):
        cls = type(name, (), {})
        globals()[name] = cls
        return cls
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def is_flash_attn_available():
    return False


def is_accelerate_available():
    return False


def is_torch_accelerator_available():
    return False
