"""CodeGen decoupled MindSpore model
CodeGen is a causal language model for code generation with RoPE.
"""

from .configuration_codegen import CodeGenConfig
from .modeling_codegen import (
    CodeGenModel,
    CodeGenForCausalLM,
)

__all__ = [
    "CodeGenConfig",
    "CodeGenModel",
    "CodeGenForCausalLM",
]
