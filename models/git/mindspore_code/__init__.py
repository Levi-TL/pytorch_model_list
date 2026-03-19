"""GIT decoupled MindSpore model
GIT is a Generative Image-to-text Transformer for vision language tasks.
"""

from .configuration_git import GitVisionConfig, GitConfig
from .modeling_git import (
    GitVisionModel,
    GitModel,
)

__all__ = [
    "GitVisionConfig",
    "GitConfig",
    "GitVisionModel",
    "GitModel",
]
