"""GPT-2 decoupled MindSpore model
GPT-2 is a language model from OpenAI.
"""

from .configuration_gpt2 import GPT2Config
from .modeling_gpt2 import (
    GPT2Model,
)

__all__ = [
    "GPT2Config",
    "GPT2Model",
]
