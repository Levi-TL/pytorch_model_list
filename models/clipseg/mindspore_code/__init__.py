"""CLIPSeg decoupled MindSpore model
CLIPSeg is a zero-shot segmentation model based on CLIP.
"""

from .configuration_clipseg import CLIPSegConfig, CLIPSegTextConfig, CLIPSegVisionConfig
from .modeling_clipseg import (
    CLIPSegPreTrainedModel,
    CLIPSegModel,
    CLIPSegTextModel,
    CLIPSegVisionModel,
)

__all__ = [
    "CLIPSegConfig",
    "CLIPSegTextConfig",
    "CLIPSegVisionConfig",
    "CLIPSegPreTrainedModel",
    "CLIPSegModel",
    "CLIPSegTextModel",
    "CLIPSegVisionModel",
]
