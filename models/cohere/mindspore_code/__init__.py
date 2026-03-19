"""Cohere decoupled MindSpore model
Cohere is a large language model with GQA (Grouped Query Attention) and RoPE.
"""

from .configuration_cohere import CohereConfig
from .modeling_cohere import (
    CohereModel,
    CohereForCausalLM,
)

__all__ = [
    "CohereConfig",
    "CohereModel",
    "CohereForCausalLM",
]
