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

"""Tests for processing_glm4v.py (MindSpore version)."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mindspore_code.processing_glm4v import (
        BatchFeature,
        Glm4vProcessor,
    )
    from mindspore_code.image_processing_glm4v import Glm4vImageProcessor
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE = False


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestBatchFeature:
    """Test cases for BatchFeature class (MindSpore)."""

    def test_initialization(self):
        """Test basic initialization."""
        feature = BatchFeature({"key1": "value1", "key2": "value2"})
        
        assert feature["key1"] == "value1"
        assert feature["key2"] == "value2"

    def test_getattr(self):
        """Test attribute-style access."""
        feature = BatchFeature({"test_key": "test_value"})
        
        assert feature.test_key == "test_value"

    def test_setattr(self):
        """Test attribute-style assignment."""
        feature = BatchFeature()
        feature.new_key = "new_value"
        
        assert feature["new_key"] == "new_value"

    def test_dict_methods(self):
        """Test dictionary methods work."""
        feature = BatchFeature({"a": 1, "b": 2})
        
        assert len(feature) == 2
        assert "a" in feature
        assert feature.keys() == {"a", "b"}.keys()


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGlm4vProcessor:
    """Test cases for Glm4vProcessor class (MindSpore)."""

    def test_initialization_default(self):
        """Test default initialization."""
        processor = Glm4vProcessor()
        
        assert isinstance(processor.image_processor, Glm4vImageProcessor)
        assert processor.tokenizer is None
        assert processor.image_token == "<|image|>"
        assert processor.video_token == "<|video|>"

    def test_initialization_custom_image_processor(self):
        """Test initialization with custom image processor."""
        custom_processor = Glm4vImageProcessor(size=448)
        processor = Glm4vProcessor(image_processor=custom_processor)
        
        assert processor.image_processor.size == 448

    def test_initialization_with_tokenizer(self):
        """Test initialization with tokenizer."""
        processor = Glm4vProcessor(tokenizer="mock_tokenizer")
        
        assert processor.tokenizer == "mock_tokenizer"

    def test_call_with_text_only(self):
        """Test processor call with text only."""
        processor = Glm4vProcessor()
        
        result = processor(text="Hello world")
        
        assert isinstance(result, BatchFeature)
        assert "input_ids" not in result or result.get("input_ids") is None

    def test_call_with_list_text(self):
        """Test processor call with list of text."""
        processor = Glm4vProcessor()
        
        result = processor(text=["Hello world", "Test text"])
        
        assert isinstance(result, BatchFeature)

    def test_call_with_none_text(self):
        """Test processor call with None text."""
        processor = Glm4vProcessor()
        
        result = processor(text=None)
        
        assert isinstance(result, BatchFeature)

    def test_image_token_property(self):
        """Test image token property."""
        processor = Glm4vProcessor()
        
        assert processor.image_token == "<|image|>"
        
        processor.image_token = "<|custom_image|>"
        assert processor.image_token == "<|custom_image|>"

    def test_video_token_property(self):
        """Test video token property."""
        processor = Glm4vProcessor()
        
        assert processor.video_token == "<|video|>"
        
        processor.video_token = "<|custom_video|>"
        assert processor.video_token == "<|custom_video|>"

    def test_call_method_signature(self):
        """Test that __call__ has expected signature."""
        processor = Glm4vProcessor()
        
        import inspect
        sig = inspect.signature(processor.__call__)
        params = list(sig.parameters.keys())
        
        assert "text" in params
        assert "images" in params
        assert "videos" in params
        assert "kwargs" in params

    def test_processor_attributes(self):
        """Test that processor has expected attributes."""
        processor = Glm4vProcessor()
        
        assert hasattr(processor, "image_processor")
        assert hasattr(processor, "tokenizer")
        assert hasattr(processor, "image_token")
        assert hasattr(processor, "video_token")
