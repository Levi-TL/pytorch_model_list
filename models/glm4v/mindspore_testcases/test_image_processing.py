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

"""Tests for image_processing_glm4v.py (MindSpore version)."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from mindspore_code.image_processing_glm4v import (
        SmartResize,
        GLM4V_IMAGE_PROCESSOR_NAME,
    )
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE = False


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestSmartResize:
    """Test cases for SmartResize (MindSpore)."""

    def test_smart_resize_single_size(self):
        """Test resizing to a single target size."""
        resize = SmartResize(size=336)
        
        original_size = (672, 672)
        output = resize(original_size)
        
        assert output == (336, 336)

    def test_smart_resize_tuple_size(self):
        """Test resizing to a tuple target size."""
        resize = SmartResize(size=(224, 336))
        
        original_size = (448, 672)
        output = resize(original_size)
        
        assert output == (224, 336)

    def test_smart_resize_maintains_aspect_ratio(self):
        """Test that resizing maintains aspect ratio."""
        resize = SmartResize(size=448)
        
        original_size = (800, 1200)
        output = resize(original_size)
        
        expected_height = 448
        expected_width = int(1200 / 800 * 448)
        
        assert output[0] == expected_height
        assert abs(output[1] - expected_width) <= 1

    def test_smart_resize_no_upsampling(self):
        """Test that smaller images are not upsampled."""
        resize = SmartResize(size=448)
        
        original_size = (200, 300)
        output = resize(original_size)
        
        assert output == (200, 300)

    def test_smart_resize_non_divisible(self):
        """Test resizing with non-divisible dimensions."""
        resize = SmartResize(size=336)
        
        original_size = (500, 800)
        output = resize(original_size)
        
        assert output[0] <= 336
        assert output[1] <= 336


@pytest.mark.skipif(not HAS_MINDSPORE, reason="MindSpore is not installed")
class TestGLM4VImageProcessorName:
    """Test cases for GLM4V_IMAGE_PROCESSOR_NAME constant."""

    def test_processor_name(self):
        """Test that processor name is defined."""
        assert GLM4V_IMAGE_PROCESSOR_NAME == "preprocessor_config.json"
