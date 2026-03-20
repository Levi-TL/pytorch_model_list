"""T5 decoupled MindSpore model
T5 is an encoder-decoder model from Google.
"""

from .configuration_t5 import T5Config
from .modeling_t5 import (
    T5Model,
)

__all__ = [
    "T5Config",
    "T5Model",
]
