# BLIP-2 MindSpore 侧工具：配置与输出结构（与 decoupling_code 对齐，无框架张量依赖）

import os
import json
from typing import Union, Any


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


class _Logger:
    def debug(self, *a, **k): pass
    def info(self, *a, **k): pass
    def warning(self, *a, **k): pass
    def error(self, *a, **k): pass


def get_logger(_name):
    return _Logger()


logging = type("Logging", (), {"get_logger": staticmethod(lambda name: get_logger(name))})()


# ---- ModelOutput 基类（与 decoupling 一致，支持 keys/__getitem__/to_tuple）----
class ModelOutput:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def keys(self):
        return [k for k in self.__dict__ if not k.startswith("_")]

    def __getitem__(self, k):
        return getattr(self, k)

    def to_tuple(self):
        return tuple(getattr(self, k) for k in self.keys())


class BaseModelOutput(ModelOutput):
    def __init__(self, last_hidden_state=None, **kwargs):
        super().__init__(last_hidden_state=last_hidden_state, **kwargs)


class BaseModelOutputWithPooling(ModelOutput):
    def __init__(self, last_hidden_state=None, pooler_output=None, hidden_states=None, attentions=None, **kwargs):
        super().__init__(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=hidden_states,
            attentions=attentions,
            **kwargs,
        )


class BaseModelOutputWithPoolingAndCrossAttentions(ModelOutput):
    def __init__(
        self,
        last_hidden_state=None,
        pooler_output=None,
        hidden_states=None,
        attentions=None,
        cross_attentions=None,
        **kwargs,
    ):
        super().__init__(
            last_hidden_state=last_hidden_state,
            pooler_output=pooler_output,
            hidden_states=hidden_states,
            attentions=attentions,
            cross_attentions=cross_attentions,
            **kwargs,
        )


class BaseModelOutputWithPast(ModelOutput):
    def __init__(self, last_hidden_state=None, past_key_values=None, hidden_states=None, attentions=None, **kwargs):
        super().__init__(
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            **kwargs,
        )


class BaseModelOutputWithPastAndCrossAttentions(ModelOutput):
    def __init__(
        self,
        last_hidden_state=None,
        past_key_values=None,
        hidden_states=None,
        attentions=None,
        cross_attentions=None,
        **kwargs,
    ):
        super().__init__(
            last_hidden_state=last_hidden_state,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
            attentions=attentions,
            cross_attentions=cross_attentions,
            **kwargs,
        )


class CausalLMOutputWithPast(ModelOutput):
    pass


class Seq2SeqLMOutput(ModelOutput):
    pass


# ---- BLIP-2 专用输出类 ----
class BaseModelOutputWithVisionQformerOutputs(BaseModelOutputWithPooling):
    r"""
    vision_outputs (`BaseModelOutputWithPooling`):
        Outputs of the vision encoder.
    qformer_outputs (`BaseModelOutputWithPoolingAndCrossAttentions`):
        Outputs of the Q-Former (Querying Transformer).
    """
    def __init__(self, vision_outputs=None, qformer_outputs=None, **kwargs):
        super().__init__(**kwargs)
        self.vision_outputs = vision_outputs
        self.qformer_outputs = qformer_outputs


class Blip2ForConditionalGenerationModelOutput(ModelOutput):
    r"""
    loss, logits, vision_outputs, qformer_outputs, language_model_outputs
    """
    def __init__(self, loss=None, logits=None, vision_outputs=None, qformer_outputs=None, language_model_outputs=None):
        super().__init__(
            loss=loss,
            logits=logits,
            vision_outputs=vision_outputs,
            qformer_outputs=qformer_outputs,
            language_model_outputs=language_model_outputs,
        )

    def to_tuple(self) -> tuple:
        out = []
        for k in self.keys():
            v = getattr(self, k)
            if k in ["vision_outputs", "qformer_outputs", "language_model_outputs"] and v is not None and hasattr(v, "to_tuple"):
                out.append(v.to_tuple())
            else:
                out.append(v)
        return tuple(out)


class Blip2ImageTextMatchingModelOutput(ModelOutput):
    r"""
    loss, logits_per_image, logits_per_text, text_embeds, image_embeds,
    text_model_output, vision_model_output
    """
    def __init__(
        self,
        loss=None,
        logits_per_image=None,
        logits_per_text=None,
        text_embeds=None,
        image_embeds=None,
        text_model_output=None,
        vision_model_output=None,
    ):
        super().__init__(
            loss=loss,
            logits_per_image=logits_per_image,
            logits_per_text=logits_per_text,
            text_embeds=text_embeds,
            image_embeds=image_embeds,
            text_model_output=text_model_output,
            vision_model_output=vision_model_output,
        )

    def to_tuple(self) -> tuple:
        out = []
        for k in self.keys():
            v = getattr(self, k)
            if k in ["text_model_output", "vision_model_output"] and v is not None and hasattr(v, "to_tuple"):
                out.append(v.to_tuple())
            else:
                out.append(v)
        return tuple(out)


class Blip2TextModelOutput(ModelOutput):
    r"""text_embeds, last_hidden_state, hidden_states, attentions"""
    def __init__(self, text_embeds=None, last_hidden_state=None, hidden_states=None, attentions=None):
        super().__init__(
            text_embeds=text_embeds,
            last_hidden_state=last_hidden_state,
            hidden_states=hidden_states,
            attentions=attentions,
        )


class Blip2VisionModelOutput(ModelOutput):
    r"""image_embeds, last_hidden_state, hidden_states, attentions"""
    def __init__(self, image_embeds=None, last_hidden_state=None, hidden_states=None, attentions=None):
        super().__init__(
            image_embeds=image_embeds,
            last_hidden_state=last_hidden_state,
            hidden_states=hidden_states,
            attentions=attentions,
        )


# ---- 装饰器与工具 ----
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


def can_return_tuple(f):
    return f


def filter_out_non_signature_kwargs(kwargs=None, fn=None):
    if fn is not None:
        return fn
    def dec(f):
        return f
    return dec


def torch_int(x):
    """返回 int。"""
    return int(x)


def apply_chunking_to_forward(forward_fn, chunk_size, chunk_dim, *input_tensors):
    """占位：不分块，直接调用 forward_fn。"""
    return forward_fn(*input_tensors)


def invert_attention_mask(attention_mask, dtype=None):
    """将 1/0 的 attention mask 转为可加在 logits 上的 mask（0 处保持，1 处变为 -10000）。"""
    import mindspore.mint as mint
    if attention_mask.ndim == 2:
        extended = attention_mask.reshape(attention_mask.shape[0], 1, 1, -1)
    elif attention_mask.ndim == 3:
        extended = attention_mask.reshape(attention_mask.shape[0], 1, attention_mask.shape[1], -1)
    else:
        extended = attention_mask
    if dtype is not None:
        extended = extended.astype(dtype)
    return (1.0 - extended) * -10000.0


class OutputRecorder:
    def __init__(self, *args, **kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


class TransformersKwargs:
    pass


class GenerationMixin:
    pass


# ---- MindSpore 框架依赖部分 ----
try:
    import mindspore.nn as nn
    import mindspore.mint as mint

    class GradientCheckpointingLayer(nn.Cell):
        """MindSpore 中简化为空壳（无梯度检查点实现也可）。"""
        def __init__(self):
            super().__init__()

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
            try:
                params = list(self.get_parameters())
                if params:
                    return params[0].dtype
                if hasattr(self, "layernorm") and hasattr(self.layernorm, "weight"):
                    return self.layernorm.weight.dtype
                return mint.float32
            except Exception:
                return mint.float32

        def invert_attention_mask(self, attention_mask):
            return invert_attention_mask(attention_mask, self.dtype)

        def post_init(self, *args, **kwargs):
            pass

    # 激活函数（mint 侧）
    _gelu = mint.nn.GELU()
    ACT2FN = {
        "gelu": _gelu,
        "relu": mint.nn.ReLU(),
        "silu": mint.nn.functional.silu,
        "gelu_new": _gelu,
        "selu": mint.nn.functional.selu,
    }
    if hasattr(mint.nn.functional, "silu"):
        ACT2FN["silu"] = mint.nn.functional.silu
    try:
        ACT2FN["quick_gelu"] = mint.nn.functional.gelu  # 若无 quick_gelu 用 gelu 近似
    except Exception:
        ACT2FN["quick_gelu"] = _gelu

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
        attn_weights = mint.matmul(query, key.transpose(0, 1, 3, 2)) * scaling
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        attn_weights = mint.softmax(attn_weights, dim=-1)
        attn_weights = mint.nn.functional.dropout(attn_weights, p=dropout)
        attn_output = mint.matmul(attn_weights, value)
        return attn_output, attn_weights

    class _AttentionFunctionRegistry:
        def __init__(self):
            self._impls = {"eager": eager_attention_forward}

        def get_interface(self, impl_name, default):
            return self._impls.get(impl_name, default)

    ALL_ATTENTION_FUNCTIONS = _AttentionFunctionRegistry()

    class initialization:
        @staticmethod
        def normal_(tensor, mean=0.0, std=1.0):
            if hasattr(mint.nn.init, "normal_"):
                mint.nn.init.normal_(tensor, mean=mean, std=std)
        @staticmethod
        def zeros_(tensor):
            if hasattr(tensor, "set_data"):
                tensor.set_data(mint.zeros(tensor.shape, tensor.dtype))
        @staticmethod
        def ones_(tensor):
            if hasattr(tensor, "set_data"):
                tensor.set_data(mint.ones(tensor.shape, tensor.dtype))
        @staticmethod
        def trunc_normal_(tensor, mean=0.0, std=1.0):
            if hasattr(mint.nn.init, "normal_"):
                mint.nn.init.normal_(tensor, mean=mean, std=std)
        @staticmethod
        def copy_(tensor, src):
            if hasattr(tensor, "set_data") and hasattr(src, "astype"):
                tensor.set_data(src.astype(tensor.dtype))

    init = initialization

except ImportError:
    GradientCheckpointingLayer = None
    PreTrainedModel = None
    ACT2FN = {}
    eager_attention_forward = None
    ALL_ATTENTION_FUNCTIONS = None
    init = None
