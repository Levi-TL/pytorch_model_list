# AudioFlamingo3 decoupled module - pure PyTorch, no external dependencies

from .configuration_audioflamingo3 import (
    AudioFlamingo3Config,
    AudioFlamingo3EncoderConfig,
)
from .modeling_audioflamingo3 import (
    AudioFlamingo3Encoder,
    AudioFlamingo3PreTrainedModel,
    AudioFlamingo3MultiModalProjector,
    AudioFlamingo3Attention,
    AudioFlamingo3EncoderLayer,
)
from .utils import (
    PreTrainedConfig,
    PreTrainedModel,
    BaseModelOutputWithPooling,
)

__all__ = [
    "AudioFlamingo3Config",
    "AudioFlamingo3EncoderConfig",
    "AudioFlamingo3Encoder",
    "AudioFlamingo3PreTrainedModel",
    "AudioFlamingo3MultiModalProjector",
    "AudioFlamingo3Attention",
    "AudioFlamingo3EncoderLayer",
    "PreTrainedConfig",
    "PreTrainedModel",
    "BaseModelOutputWithPooling",
]
