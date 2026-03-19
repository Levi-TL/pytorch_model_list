"""CLAP decoupled MindSpore model
CLAP is a Contrastive Language-Audio Pre-training model for audio-text understanding.
"""

from .configuration_clap import ClapConfig, ClapTextConfig, ClapAudioConfig
from .modeling_clap import (
    ClapPreTrainedModel,
    ClapModel,
    ClapTextModel,
    ClapAudioModel,
)

__all__ = [
    "ClapConfig",
    "ClapTextConfig",
    "ClapAudioConfig",
    "ClapPreTrainedModel",
    "ClapModel",
    "ClapTextModel",
    "ClapAudioModel",
]
