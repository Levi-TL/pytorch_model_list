"""Cohere2 decoupled MindSpore model
Cohere2 is an improved large language model with sliding window attention.
"""

from .configuration_cohere2 import Cohere2Config
from .modeling_cohere2 import (
    Cohere2Model,
    Cohere2ForCausalLM,
)

__all__ = [
    "Cohere2Config",
    "Cohere2Model",
    "Cohere2ForCausalLM",
]
