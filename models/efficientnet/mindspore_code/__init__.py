"""EfficientNet decoupled MindSpore model
EfficientNet is a vision model with compound scaling.
"""

from .configuration_efficientnet import EfficientNetConfig
from .modeling_efficientnet import (
    EfficientNetModel,
)

__all__ = [
    "EfficientNetConfig",
    "EfficientNetModel",
]
