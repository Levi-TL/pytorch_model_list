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

from typing import Any, Dict, List, Optional, Union
from PIL import Image

from .image_processing_glm4v import Glm4vImageProcessor


class BatchFeature(Dict[str, Any]):
    """
    A simple wrapper around a dictionary that adds a few convenience methods.
    """
    def __getattr__(self, key: str) -> Any:
        return self[key]

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


class Glm4vProcessor:
    """
    Processor for GLM4v model, handling both image and text inputs.
    """

    def __init__(self, image_processor: Optional[Glm4vImageProcessor] = None, tokenizer: Optional[Any] = None):
        """
        Initialize the processor.

        Args:
            image_processor (`Glm4vImageProcessor`, *optional*):
                The image processor to use for image inputs.
            tokenizer (`Any`, *optional*):
                The tokenizer to use for text inputs.
        """
        self.image_processor = image_processor if image_processor is not None else Glm4vImageProcessor()
        self.tokenizer = tokenizer
        self.image_token = "<|image|>"
        self.video_token = "<|video|>"

    def __call__(
        self,
        text: Optional[Union[str, List[str]]] = None,
        images: Optional[Union[Image.Image, List[Image.Image]]] = None,
        videos: Optional[Union[List[Image.Image], List[List[Image.Image]]]] = None,
        **kwargs,
    ) -> BatchFeature:
        """
        Process input text and images.

        Args:
            text (`str` or `List[str]`, *optional*):
                The text to process.
            images (`Image.Image` or `List[Image.Image]`, *optional*):
                The images to process.
            videos (`List[Image.Image]` or `List[List[Image.Image]]`, *optional*):
                The videos to process.

        Returns:
            `BatchFeature`:
                A dictionary containing the processed inputs.
        """
        if text is None:
            text = [""]
        elif not isinstance(text, list):
            text = [text]

        text = [t if t is not None else "" for t in text]
        text = text.copy()  # below lines change text in-place

        image_inputs = {}
        video_inputs = {}
        image_grid_thw = None
        video_grid_thw = None

        if images is not None:
            image_inputs = self.image_processor(images=images)
            image_grid_thw = image_inputs["image_grid_thw"]

        if videos is not None:
            # Currently, video processing is not implemented in the simplified processor
            pass

        if image_grid_thw is not None:
            merge_length = self.image_processor.merge_size**2
            index = 0
            for i in range(len(text)):
                while self.image_token in text[i]:
                    num_image_tokens = image_grid_thw[index].prod() // merge_length
                    text[i] = text[i].replace(self.image_token, "<|placeholder|>" * num_image_tokens, 1)
                    index += 1
                text[i] = text[i].replace("<|placeholder|>", self.image_token)

        if video_grid_thw is not None:
            # Currently, video processing is not implemented in the simplified processor
            pass

        if self.tokenizer is not None:
            # Tokenize the text
            text_inputs = self.tokenizer(
                text,
                padding=False,
                return_token_type_ids=False,
                return_tensors="pt",
                **kwargs,
            )
            image_inputs.update(text_inputs)

        return BatchFeature(image_inputs)


__all__ = ["Glm4vProcessor"]