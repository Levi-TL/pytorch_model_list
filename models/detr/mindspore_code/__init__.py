"""DETR decoupled MindSpore model
DETR is an end-to-end object detection model using transformers.
"""

from .configuration_detr import DetrConfig
from .modeling_detr import (
    DetrModel,
)

__all__ = [
    "DetrConfig",
    "DetrModel",
]
