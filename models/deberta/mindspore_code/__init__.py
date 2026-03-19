"""DeBERTa decoupled MindSpore model
DeBERTa is a BERT-like model with disentangled attention mechanism.
"""

from .configuration_deberta import DebertaConfig
from .modeling_deberta import (
    DebertaModel,
)

__all__ = [
    "DebertaConfig",
    "DebertaModel",
]
