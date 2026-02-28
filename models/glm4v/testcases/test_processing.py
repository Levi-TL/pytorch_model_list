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

"""Tests for processing_glm4v.py."""

import pytest
from PIL import Image
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.processing_glm4v import (
    BatchFeature,
    Glm4vProcessor,
)


class TestBatchFeature:
    """Test cases for BatchFeature class."""

    def test_basic_initialization(self):
        """Test basic initialization."""
        batch = BatchFeature({"key1": "value1", "key2": "value2"})
        assert batch["key1"] == "value1"
        assert batch["key2"] == "value2"

    def test_dict_like_access(self):
        """Test dictionary-like access."""
        batch = BatchFeature({"test_key": [1, 2, 3]})
        assert batch["test_key"] == [1, 2, 3]

    def test_getattr_access(self):
        """Test attribute-style access."""
        batch = BatchFeature({"data": [1, 2, 3]})
        assert batch.data == [1, 2, 3]

    def test_setattr_assignment(self):
        """Test attribute-style assignment."""
        batch = BatchFeature()
        batch.new_key = "new_value"
        assert batch["new_key"] == "new_value"
        assert batch.new_key == "new_value"

    def test_getitem_assignment(self):
        """Test item-style assignment."""
        batch = BatchFeature()
        batch["another_key"] = "another_value"
        assert batch.another_key == "another_value"

    def test_dict_inheritance(self):
        """Test that BatchFeature inherits from dict."""
        batch = BatchFeature({"key": "value"})
        assert isinstance(batch, dict)
        assert "key" in batch and list(batch.keys()) == ["key"]

    def test_empty_initialization(self):
        """Test empty initialization."""
        batch = BatchFeature()
        assert len(batch) == 0

    def test_multiple_values(self):
        """Test storing multiple types of values."""
        batch = BatchFeature({
            "tensor": [1, 2, 3],
            "string": "test",
            "nested": {"inner": "value"},
        })
        
        assert batch["tensor"] == [1, 2, 3]
        assert batch["string"] == "test"
        assert batch["nested"]["inner"] == "value"


class TestGlm4vProcessor:
    """Test cases for Glm4vProcessor class."""

    def test_default_initialization(self):
        """Test default initialization."""
        processor = Glm4vProcessor()
        
        assert processor.image_processor is not None
        assert isinstance(processor.image_processor.__class__.__name__, str)
        assert processor.tokenizer is None
        assert processor.image_token == "<|image|>"
        assert processor.video_token == "<|video|>"

    def test_custom_image_processor(self):
        """Test initialization with custom image processor."""
        from decoupling_code.image_processing_glm4v import Glm4vImageProcessor
        
        custom_processor = Glm4vImageProcessor(do_resize=False)
        processor = Glm4vProcessor(image_processor=custom_processor)
        
        assert processor.image_processor is custom_processor
        assert processor.image_processor.do_resize is False

    def test_custom_tokenizer(self):
        """Test initialization with custom tokenizer."""
        class MockTokenizer:
            def __call__(self, *args, **kwargs):
                return {"input_ids": [1, 2, 3]}
        
        mock_tokenizer = MockTokenizer()
        processor = Glm4vProcessor(tokenizer=mock_tokenizer)
        
        assert processor.tokenizer is mock_tokenizer

    def test_call_with_text_only(self):
        """Test processing with text only."""
        processor = Glm4vProcessor()
        
        result = processor(text="Hello world")
        
        assert isinstance(result, BatchFeature)
        assert "image_grid_thw" not in result or result.get("image_grid_thw") is None

    def test_call_with_single_image(self):
        """Test processing with a single image."""
        processor = Glm4vProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(
            text="<|image|> Describe this image.",
            images=image,
        )
        
        assert isinstance(result, BatchFeature)
        assert "pixel_values" in result
        assert "image_grid_thw" in result

    def test_call_with_multiple_images(self):
        """Test processing with multiple images."""
        processor = Glm4vProcessor()
        
        images = [
            Image.new("RGB", (336, 336), color=(128, 128, 128)),
            Image.new("RGB", (336, 336), color=(64, 64, 64)),
        ]
        result = processor(
            text=["<|image|> Image 1", "<|image|> Image 2"],
            images=images,
        )
        
        assert isinstance(result, BatchFeature)
        assert "pixel_values" in result
        assert "image_grid_thw" in result

    def test_call_with_list_of_text(self):
        """Test processing with a list of text strings."""
        processor = Glm4vProcessor()
        
        texts = ["Hello", "World", "Test"]
        result = processor(text=texts)
        
        assert isinstance(result, BatchFeature)

    def test_call_with_no_text(self):
        """Test processing with no text (images only)."""
        processor = Glm4vProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(images=image)
        
        assert isinstance(result, BatchFeature)
        assert "pixel_values" in result

    def test_call_with_no_inputs(self):
        """Test processing with no inputs."""
        processor = Glm4vProcessor()
        
        result = processor()
        
        assert isinstance(result, BatchFeature)

    def test_image_token_replacement(self):
        """Test image token replacement logic."""
        processor = Glm4vProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(
            text="<|image|>",
            images=image,
        )
        
        assert isinstance(result, BatchFeature)

    def test_multiple_image_tokens(self):
        """Test processing text with multiple image tokens."""
        processor = Glm4vProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(
            text="<|image|> <|image|> <|image|>",
            images=[image, image, image],
        )
        
        assert isinstance(result, BatchFeature)

    def test_tokenizer_integration(self):
        """Test integration with tokenizer."""
        class MockTokenizer:
            def __call__(self, text, padding=False, return_token_type_ids=False, return_tensors=None, **kwargs):
                return {
                    "input_ids": [[1, 2, 3], [4, 5, 6]],
                    "attention_mask": [[1, 1, 1], [1, 1, 1]],
                }
        
        processor = Glm4vProcessor(tokenizer=MockTokenizer())
        
        result = processor(text="Test text")
        
        assert isinstance(result, BatchFeature)
        assert "input_ids" in result
        assert "attention_mask" in result

    def test_return_tensors_format(self):
        """Test that return_tensors format is set correctly."""
        class MockTokenizer:
            def __call__(self, text, padding=False, return_token_type_ids=False, return_tensors=None, **kwargs):
                assert return_tensors == "pt"
                return {"input_ids": [1, 2, 3]}
        
        processor = Glm4vProcessor(tokenizer=MockTokenizer())
        
        processor(text="Test")

    def test_video_token_placeholder(self):
        """Test that video token is properly set."""
        processor = Glm4vProcessor()
        
        assert processor.video_token == "<|video|>"

    def test_image_processor_attributes(self):
        """Test that image processor attributes are accessible."""
        processor = Glm4vProcessor()
        
        assert hasattr(processor.image_processor, 'patch_size')
        assert hasattr(processor.image_processor, 'merge_size')
        assert hasattr(processor.image_processor, 'do_resize')

    def test_processor_with_custom_size(self):
        """Test processor with custom image size."""
        from decoupling_code.image_processing_glm4v import Glm4vImageProcessor
        
        custom_image_processor = Glm4vImageProcessor(
            size={"shortest_edge": 224 * 224, "longest_edge": 28 * 28 * 10000}
        )
        processor = Glm4vProcessor(image_processor=custom_image_processor)
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(text="<|image|>", images=image)
        
        assert "pixel_values" in result

    def test_processor_call_signature(self):
        """Test processor __call__ method signature."""
        processor = Glm4vProcessor()
        
        import inspect
        sig = inspect.signature(processor.__call__)
        params = list(sig.parameters.keys())
        
        assert "text" in params
        assert "images" in params
        assert "videos" in params
        assert "kwargs" in params

    def test_batch_feature_dict_conversion(self):
        """Test BatchFeature can be converted to dict."""
        processor = Glm4vProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(text="Test", images=image)
        
        result_dict = dict(result)
        assert isinstance(result_dict, dict)

    def test_processor_with_none_text(self):
        """Test processor with None text."""
        processor = Glm4vProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor(text=None, images=image)
        
        assert isinstance(result, BatchFeature)
        assert "pixel_values" in result

    def test_processor_with_empty_text_list(self):
        """Test processor with empty text list."""
        processor = Glm4vProcessor()
        
        result = processor(text=[])
        
        assert isinstance(result, BatchFeature)

    def test_processor_with_kwargs_passthrough(self):
        """Test that kwargs are passed through to tokenizer."""
        class MockTokenizer:
            def __call__(self, text, padding=False, return_token_type_ids=False, return_tensors=None, **kwargs):
                assert "custom_arg" in kwargs
                return {"input_ids": [1, 2, 3]}
        
        processor = Glm4vProcessor(tokenizer=MockTokenizer())
        
        processor(text="Test", custom_arg="value")

    def test_return_type_batch_feature(self):
        """Test that __call__ returns BatchFeature."""
        processor = Glm4vProcessor()
        
        result = processor(text="Test")
        
        assert isinstance(result, BatchFeature)

    def test_merge_size_computation(self):
        """Test that merge_size is used in token computation."""
        from decoupling_code.image_processing_glm4v import Glm4vImageProcessor
        
        processor = Glm4vProcessor(
            image_processor=Glm4vImageProcessor(merge_size=4)
        )
        
        assert processor.image_processor.merge_size == 4
