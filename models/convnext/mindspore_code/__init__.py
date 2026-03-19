"""ConvNeXT decoupled MindSpore model
ConvNeXT is a pure convolutional vision model.
"""

from .configuration_convnext import ConvNextConfig
from .modeling_convnext import (
    ConvNextModel,
)

__all__ = [
    "ConvNextConfig",
    "ConvNextModel",
]
