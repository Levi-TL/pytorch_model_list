# Copyright 2025 The ZhipuAI Inc. team and HuggingFace Inc. team. All rights reserved.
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

"""MindSpore implementation of GLM4V models."""

from .utils import (
    Cache,
    DynamicCache,
    ModelOutput,
    BaseModelOutputWithPast,
    RopeParameters,
    create_causal_mask,
    eager_attention_forward,
    ACT2FN,
    maybe_autocast,
    rotate_half,
)

from .configuration_glm4v import (
    Glm4vVisionConfig,
    Glm4vTextConfig,
    Glm4vConfig,
)

from .modular_glm4v import (
    Glm4RotaryEmbedding,
    Glm4MLP,
    Glm4RMSNorm,
    Glm4vRMSNorm,
    Glm4VisionMlp,
    Glm4vVisionPatchEmbed,
    Glm4vVisionRotaryEmbedding,
    Glm4vVisionPatchMerger,
    Glm4vVisionEmbeddings,
    Glm4vVisionAttention,
    Glm4vVisionBlock,
    Glm4vTextRotaryEmbedding,
    Glm4vTextAttention,
    Glm4vTextMLP,
    Glm4vTextDecoderLayer,
    Glm4vModelOutputWithPast,
    Glm4vVisionModel,
    Glm4vTextModel,
    Glm4vModel,
    Glm4vCausalLMOutputWithPast,
    Glm4vForConditionalGeneration,
)

from .image_processing_glm4v import (
    Glm4vImageProcessor,
)

from .processing_glm4v import (
    Glm4vProcessor,
)

__all__ = [
    # Configs
    "Glm4vVisionConfig",
    "Glm4vTextConfig",
    "Glm4vConfig",
    
    # Models
    "Glm4vVisionModel",
    "Glm4vTextModel",
    "Glm4vModel",
    "Glm4vForConditionalGeneration",
    
    # Processor
    "Glm4vImageProcessor",
    "Glm4vProcessor",
    
    # Utilities
    "Cache",
    "DynamicCache",
    "ModelOutput",
    "BaseModelOutputWithPast",
    "RopeParameters",
    "ACT2FN",
    "rotate_half",
]
