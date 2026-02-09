# Copyright 2025 The Qwen team, Alibaba Group and HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Qwen3OmniMoe standalone model initialization."""

from .modeling_qwen3_omni_moe import (
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeVisionConfig,
    Qwen3OmniMoeAudioConfig,
    Qwen3OmniMoeVisionModel,
    Qwen3OmniMoeAudioModel,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeModel,
    Qwen3OmniMoePreTrainedModel,
    Qwen3OmniMoeTextModel,
    Qwen3OmniMoeCausalLMOutputWithPast,
    Qwen3OmniMoeMoeCausalLMOutputWithPast,
    load_balancing_loss_func,
)


__all__ = [
    "Qwen3OmniMoeConfig",
    "Qwen3OmniMoeTextConfig",
    "Qwen3OmniMoeVisionConfig",
    "Qwen3OmniMoeAudioConfig",
    "Qwen3OmniMoeVisionModel",
    "Qwen3OmniMoeAudioModel",
    "Qwen3OmniMoeForConditionalGeneration",
    "Qwen3OmniMoeModel",
    "Qwen3OmniMoePreTrainedModel",
    "Qwen3OmniMoeTextModel",
    "Qwen3OmniMoeCausalLMOutputWithPast",
    "Qwen3OmniMoeMoeCausalLMOutputWithPast",
    "load_balancing_loss_func",
]
