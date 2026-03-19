"""ERNIE decoupled MindSpore model
ERNIE is Baidu's pre-trained model for Chinese NLP.
"""

from .configuration_ernie import ErnieConfig
from .modeling_ernie import (
    ErnieModel,
)

__all__ = [
    "ErnieConfig",
    "ErnieModel",
]
