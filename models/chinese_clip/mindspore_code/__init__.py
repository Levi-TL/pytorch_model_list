"""Chinese-CLIP decoupled MindSpore model
Chinese-CLIP is a multi-modal vision and language model for Chinese text-image understanding.
"""

from .configuration_chinese_clip import ChineseCLIPConfig, ChineseCLIPTextConfig, ChineseCLIPVisionConfig
from .modeling_chinese_clip import (
    ChineseCLIPPreTrainedModel,
    ChineseCLIPModel,
    ChineseCLIPTextModel,
    ChineseCLIPVisionModel,
)

__all__ = [
    "ChineseCLIPConfig",
    "ChineseCLIPTextConfig",
    "ChineseCLIPVisionConfig",
    "ChineseCLIPPreTrainedModel",
    "ChineseCLIPModel",
    "ChineseCLIPTextModel",
    "ChineseCLIPVisionModel",
]
