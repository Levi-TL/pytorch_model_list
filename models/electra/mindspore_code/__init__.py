"""ELECTRA decoupled MindSpore model
ELECTRA is a BERT-like model trained with a discriminator objective.
"""

from .configuration_electra import ElectraConfig
from .modeling_electra import (
    ElectraModel,
)

__all__ = [
    "ElectraConfig",
    "ElectraModel",
]
