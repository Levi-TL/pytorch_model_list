"""ConvNeXT decoupled PyTorch model
ConvNeXT is a pure convolutional vision model that modernizes ResNet with design choices from Vision Transformers.
"""

from .configuration_convnext import ConvNextConfig
from .modeling_convnext import (
    ConvNextModel,
)

__all__ = [
    "ConvNextConfig",
    "ConvNextModel",
]
