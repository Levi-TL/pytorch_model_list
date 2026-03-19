"""Gemma decoupled MindSpore model
Gemma is a family of lightweight, state-of-the-art open models by Google.
"""

from .configuration_gemma import GemmaConfig
from .modeling_gemma import (
    GemmaModel,
)

__all__ = [
    "GemmaConfig",
    "GemmaModel",
]
