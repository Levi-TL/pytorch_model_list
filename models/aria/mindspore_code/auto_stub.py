# Aria MindSpore auto stub

import mindspore
from mindspore import nn, mint

from .utils import PreTrainedConfig, BaseModelOutputWithPooling


class Idefics3VisionConfig(PreTrainedConfig):
    model_type = "idefics3_vision"

    def __init__(self, hidden_size=1280, num_attention_heads=16, patch_size=14, **kwargs):
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.patch_size = patch_size
        super().__init__(**kwargs)


CONFIG_MAPPING = {"idefics3_vision": Idefics3VisionConfig}


class StubVisionTower(nn.Cell):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def construct(self, pixel_values, patch_attention_mask=None, output_hidden_states=True, return_dict=None, **kwargs):
        if return_dict is None:
            return_dict = True
        batch, channels, h, w = pixel_values.shape
        patch_size = self.config.patch_size
        num_patches_h = h // patch_size
        num_patches_w = w // patch_size
        num_patches = num_patches_h * num_patches_w
        hidden_size = self.config.hidden_size
        dtype = pixel_values.dtype
        hidden = mint.zeros((batch, num_patches, hidden_size), dtype=dtype)
        hidden_states = (hidden,)
        if return_dict:
            out = BaseModelOutputWithPooling(last_hidden_state=hidden, hidden_states=hidden_states)
            out.pooler_output = None
            return out
        return (hidden,)


def _auto_model_from_config(config):
    model_type = getattr(config, "model_type", None)
    if model_type == "idefics3_vision":
        return StubVisionTower(config)
    if model_type == "aria_text":
        from .modeling_aria import AriaTextModel
        return AriaTextModel(config)
    raise ValueError(f"Unknown model_type: {model_type}")


class AutoModel:
    @staticmethod
    def from_config(config):
        return _auto_model_from_config(config)
