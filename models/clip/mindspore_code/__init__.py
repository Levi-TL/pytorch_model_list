"""CLIP decoupled MindSpore model
CLIP is a multi-modal vision and language model for contrastive learning.
"""

from .configuration_clip import CLIPConfig, CLIPTextConfig, CLIPVisionConfig
from .modeling_clip import (
    CLIPPreTrainedModel,
    CLIPModel,
    CLIPTextModel,
    CLIPVisionModel,
)

__all__ = [
    "CLIPConfig",
    "CLIPTextConfig",
    "CLIPVisionConfig",
    "CLIPPreTrainedModel",
    "CLIPModel",
    "CLIPTextModel",
    "CLIPVisionModel",
]
