"""DistilBERT decoupled MindSpore model
DistilBERT is a distilled version of BERT, smaller and faster.
"""

from .configuration_distilbert import DistilBertConfig
from .modeling_distilbert import (
    DistilBertModel,
)

__all__ = [
    "DistilBertConfig",
    "DistilBertModel",
]
