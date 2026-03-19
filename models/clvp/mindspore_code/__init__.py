"""CLVP decoupled MindSpore model
CLVP is a Conditional Latent Variable Prediction model for text-to-speech synthesis.
"""

from .configuration_clvp import ClvpConfig, ClvpEncoderConfig
from .modeling_clvp import (
    ClvpPreTrainedModel,
    ClvpModel,
    ClvpEncoder,
)

__all__ = [
    "ClvpConfig",
    "ClvpEncoderConfig",
    "ClvpPreTrainedModel",
    "ClvpModel",
    "ClvpEncoder",
]
