# Copyright 2025 Autoformer decoupled utils
import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, Dict, Any, List, Tuple
from dataclasses import dataclass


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


class PreTrainedModel(nn.Module):
    config_class = None
    base_model_prefix = "model"
    input_modalities = ("time",)
    main_input_name = "past_values"
    supports_gradient_checkpointing = True

    def __init__(self, config: PreTrainedConfig):
        super().__init__()
        self.config = config

    @classmethod
    def _from_config(cls, config, **kwargs):
        return cls(config, **kwargs)

    def post_init(self):
        self.init_weights()

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                module.weight.data.normal_(mean=0.0, std=self.config.init_std if hasattr(self.config, 'init_std') else 0.02)
                if module.bias is not None:
                    module.bias.data.zero_()
            elif isinstance(module, nn.Embedding):
                module.weight.data.normal_(mean=0.0, std=self.config.init_std if hasattr(self.config, 'init_std') else 0.02)

    def get_decoder(self):
        base_model = getattr(self, self.base_model_prefix, self)
        return getattr(base_model, 'decoder', None)

    @torch.no_grad()
    def _init_weights(self, module: nn.Module):
        std = self.config.init_std if hasattr(self.config, 'init_std') else 0.02
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
        elif isinstance(module, nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()


# ---------- Model Outputs ----------
class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __getitem__(self, item):
        if isinstance(item, int):
            values = [v for k, v in self.__dict__.items() if not k.startswith("_")]
            return values[item]
        elif isinstance(item, slice):
            values = [v for k, v in self.__dict__.items() if not k.startswith("_")]
            return tuple(values[item])
        return getattr(self, item)

    def __iter__(self):
        return iter(self.__dict__.values())

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


class BaseModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, hidden_states=None, attentions=None):
        super().__init__()
        self.last_hidden_state = last_hidden_state
        self.hidden_states = hidden_states
        self.attentions = attentions


@dataclass
class AutoFormerDecoderOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    trend: torch.FloatTensor = None
    past_key_values: Any = None
    hidden_states: tuple = None
    attentions: tuple = None
    cross_attentions: tuple = None


@dataclass
class AutoformerModelOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    trend: torch.FloatTensor = None
    past_key_values: Any = None
    decoder_hidden_states: tuple = None
    decoder_attentions: tuple = None
    cross_attentions: tuple = None
    encoder_last_hidden_state: torch.FloatTensor = None
    encoder_hidden_states: tuple = None
    encoder_attentions: tuple = None
    loc: torch.FloatTensor = None
    scale: torch.FloatTensor = None
    static_features: torch.FloatTensor = None


class Seq2SeqTSPredictionOutput(ModelOutput):
    def __init__(self, loss=None, params=None, past_key_values=None,
                 decoder_hidden_states=None, decoder_attentions=None,
                 cross_attentions=None, encoder_last_hidden_state=None,
                 encoder_hidden_states=None, encoder_attentions=None,
                 loc=None, scale=None, static_features=None):
        super().__init__()
        self.loss = loss
        self.params = params
        self.past_key_values = past_key_values
        self.decoder_hidden_states = decoder_hidden_states
        self.decoder_attentions = decoder_attentions
        self.cross_attentions = cross_attentions
        self.encoder_last_hidden_state = encoder_last_hidden_state
        self.encoder_hidden_states = encoder_hidden_states
        self.encoder_attentions = encoder_attentions
        self.loc = loc
        self.scale = scale
        self.static_features = static_features


class SampleTSPredictionOutput(ModelOutput):
    def __init__(self, sequences=None):
        super().__init__()
        self.sequences = sequences


# ---------- Cache ----------
class Cache:
    def __init__(self, **kwargs):
        self.key_cache = []
        self.value_cache = []
        self.is_updated = {}
        for k, v in kwargs.items():
            setattr(self, k, v)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        if layer_idx < len(self.key_cache):
            key_states = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            value_states = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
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


class EncoderDecoderCache:
    def __init__(self, self_attention_cache, cross_attention_cache):
        self.self_attention_cache = self_attention_cache
        self.cross_attention_cache = cross_attention_cache
        self.is_updated = {}


# ---------- Activations ----------
def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))))


def relu(x):
    return F.relu(x)


ACT2FN = {
    "gelu": gelu,
    "relu": relu,
}


# ---------- Initialization ----------
class initialization:
    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        tensor.data.normal_(mean=mean, std=std)

    @staticmethod
    def zeros_(tensor):
        tensor.data.zero_()

    @staticmethod
    def copy_(dst, src):
        dst.data.copy_(src.data)

    @staticmethod
    def ones_(tensor):
        tensor.data.fill_(1.0)


init = initialization()


# ---------- Gradient Checkpointing ----------
class GradientCheckpointingLayer(nn.Module):
    """支持梯度检查点的层基类"""
    def __init__(self):
        super().__init__()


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


# ---------- Masking ----------
def create_bidirectional_mask(
    config,
    inputs_embeds: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    encoder_hidden_states: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Create bidirectional attention mask for time series"""
    if attention_mask is None:
        return None

    bsz, seq_len, _ = inputs_embeds.shape
    dtype = inputs_embeds.dtype
    min_dtype = torch.finfo(dtype).min

    # Expand attention mask to 4D [batch, 1, tgt_len, src_len]
    if attention_mask.dim() == 2:
        mask_4d = attention_mask[:, None, None, :].expand(bsz, 1, seq_len, seq_len)
        mask_4d = mask_4d.to(dtype)
        # Convert 0s to min_dtype for masking
        mask_4d = torch.where(mask_4d == 1, torch.tensor(0, dtype=dtype), min_dtype)
    else:
        mask_4d = attention_mask

    return mask_4d


# ---------- Distribution Outputs ----------
class StudentTOutput:
    def __init__(self, dim: int = 1):
        self.dim = dim
        self.event_shape = ()

    def get_parameter_projection(self, feature_size: int):
        return nn.Linear(feature_size, 3 * self.dim)

    def distribution(self, params, loc=None, scale=None):
        # Simplified StudentT distribution
        df, loc_param, scale_param = torch.chunk(params, 3, dim=-1)
        df = 2.0 + F.softplus(df)
        if loc is not None:
            loc_param = loc_param + loc.unsqueeze(1) if loc.dim() == 2 else loc_param + loc
        if scale is not None:
            scale_param = F.softplus(scale_param) * scale.unsqueeze(1) if scale.dim() == 2 else F.softplus(scale_param) * scale
        return torch.distributions.StudentT(df.squeeze(-1), loc_param.squeeze(-1), scale_param.squeeze(-1))


class NormalOutput:
    def __init__(self, dim: int = 1):
        self.dim = dim
        self.event_shape = ()

    def get_parameter_projection(self, feature_size: int):
        return nn.Linear(feature_size, 2 * self.dim)

    def distribution(self, params, loc=None, scale=None):
        loc_param, scale_param = torch.chunk(params, 2, dim=-1)
        if loc is not None:
            loc_param = loc_param + loc.unsqueeze(1) if loc.dim() == 2 else loc_param + loc
        if scale is not None:
            scale_param = F.softplus(scale_param) * scale.unsqueeze(1) if scale.dim() == 2 else F.softplus(scale_param) * scale
        return torch.distributions.Normal(loc_param.squeeze(-1), scale_param.squeeze(-1))


class NegativeBinomialOutput:
    def __init__(self, dim: int = 1):
        self.dim = dim
        self.event_shape = ()

    def get_parameter_projection(self, feature_size: int):
        return nn.Linear(feature_size, 2 * self.dim)

    def distribution(self, params, loc=None, scale=None):
        total_count, logits = torch.chunk(params, 2, dim=-1)
        total_count = F.softplus(total_count)
        return torch.distributions.NegativeBinomial(total_count.squeeze(-1), logits=logits.squeeze(-1))


# ---------- Decorators ----------
def auto_docstring(*args, **kwargs):
    """Decorator that adds docstring (simplified)"""
    if len(args) == 1 and callable(args[0]):
        # Used as @auto_docstring without parentheses
        return args[0]
    def decorator(func):
        return func
    return decorator


def can_return_tuple(func):
    return func
