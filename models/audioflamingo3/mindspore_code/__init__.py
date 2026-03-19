# AudioFlamingo3 MindSpore Code

from .configuration_audioflamingo3 import AudioFlamingo3Config, AudioFlamingo3EncoderConfig
from .modeling_audioflamingo3 import (
    AudioFlamingo3ForConditionalGeneration,
    AudioFlamingo3PreTrainedModel,
    AudioFlamingo3Encoder,
    AudioFlamingo3Attention,
    AudioFlamingo3EncoderLayer,
    AudioFlamingo3MultiModalProjector,
)

__all__ = [
    "AudioFlamingo3Config",
    "AudioFlamingo3EncoderConfig",
    "AudioFlamingo3ForConditionalGeneration",
    "AudioFlamingo3PreTrainedModel",
    "AudioFlamingo3Encoder",
    "AudioFlamingo3Attention",
    "AudioFlamingo3EncoderLayer",
    "AudioFlamingo3MultiModalProjector",
]
