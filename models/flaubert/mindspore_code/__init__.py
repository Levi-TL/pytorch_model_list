"""Flaubert decoupled MindSpore model
Flaubert is a French language model based on XLM.
"""

from .configuration_flaubert import FlaubertConfig
from .modeling_flaubert import (
    FlaubertModel,
)

__all__ = [
    "FlaubertConfig",
    "FlaubertModel",
]
