"""Falcon decoupled MindSpore model
Falcon is an open-source large language model by TII.
"""

from .configuration_falcon import FalconConfig
from .modeling_falcon import (
    FalconModel,
)

__all__ = [
    "FalconConfig",
    "FalconModel",
]
