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

"""Tests for image_processing_glm4v.py."""

import pytest
import numpy as np
from PIL import Image
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.image_processing_glm4v import (
    Glm4vImageProcessor,
    smart_resize,
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
)


class TestSmartResize:
    """Test cases for smart_resize function."""

    def test_valid_resize(self):
        """Test valid resize parameters."""
        h, w = smart_resize(
            num_frames=2,
            height=336,
            width=336,
        )
        assert isinstance(h, int)
        assert isinstance(w, int)
        assert h > 0
        assert w > 0

    def test_resize_maintains_aspect_ratio(self):
        """Test that resize maintains aspect ratio."""
        h, w = smart_resize(
            num_frames=2,
            height=672,
            width=336,
        )
        aspect_ratio_original = 672 / 336
        aspect_ratio_resized = h / w
        assert abs(aspect_ratio_original - aspect_ratio_resized) < 0.01

    def test_min_pixels_constraint(self):
        """Test min_pixels constraint."""
        h, w = smart_resize(
            num_frames=2,
            height=100,
            width=100,
            min_pixels=12544,
        )
        assert h * w >= 12544

    def test_max_pixels_constraint(self):
        """Test max_pixels constraint."""
        h, w = smart_resize(
            num_frames=2,
            height=1000,
            width=1000,
            max_pixels=1000000,
        )
        assert h * w <= 1000000

    def test_temporal_factor_too_small(self):
        """Test error when num_frames < temporal_factor."""
        with pytest.raises(ValueError, match="must be larger than temporal_factor"):
            smart_resize(
                num_frames=1,
                height=336,
                width=336,
                temporal_factor=2,
            )

    def test_dimension_too_small(self):
        """Test error when dimension < factor."""
        with pytest.raises(ValueError, match="must be larger than factor"):
            smart_resize(
                num_frames=2,
                height=10,
                width=336,
                factor=28,
            )

    def test_aspect_ratio_too_extreme(self):
        """Test error when aspect ratio is too extreme."""
        with pytest.raises(ValueError, match="absolute aspect ratio must be smaller than 200"):
            smart_resize(
                num_frames=2,
                height=1000,
                width=5,
            )

    def test_factor_alignment(self):
        """Test that resized dimensions are aligned to factor."""
        h, w = smart_resize(
            num_frames=2,
            height=350,
            width=350,
            factor=28,
        )
        assert h % 28 == 0
        assert w % 28 == 0


class TestGlm4vImageProcessor:
    """Test cases for Glm4vImageProcessor."""

    def test_default_initialization(self):
        """Test default initialization."""
        processor = Glm4vImageProcessor()
        
        assert processor.do_resize is True
        assert processor.do_rescale is True
        assert processor.do_normalize is True
        assert processor.do_convert_rgb is True
        assert processor.patch_size == 14
        assert processor.temporal_patch_size == 2
        assert processor.merge_size == 2

    def test_default_size_parameters(self):
        """Test default size parameters."""
        processor = Glm4vImageProcessor()
        
        assert processor.size["shortest_edge"] == 112 * 112
        assert processor.size["longest_edge"] == 28 * 28 * 15000
        assert processor.rescale_factor == 1 / 255

    def test_custom_initialization(self):
        """Test custom initialization."""
        processor = Glm4vImageProcessor(
            do_resize=False,
            patch_size=16,
            temporal_patch_size=4,
            merge_size=4,
        )
        
        assert processor.do_resize is False
        assert processor.patch_size == 16
        assert processor.temporal_patch_size == 4
        assert processor.merge_size == 4

    def test_custom_image_mean_std(self):
        """Test custom image mean and std."""
        custom_mean = [0.5, 0.5, 0.5]
        custom_std = [0.5, 0.5, 0.5]
        
        processor = Glm4vImageProcessor(
            image_mean=custom_mean,
            image_std=custom_std,
        )
        
        assert processor.image_mean == custom_mean
        assert processor.image_std == custom_std

    def test_default_image_mean_std(self):
        """Test default image mean and std."""
        processor = Glm4vImageProcessor()
        
        assert processor.image_mean == OPENAI_CLIP_MEAN
        assert processor.image_std == OPENAI_CLIP_STD

    def test_invalid_size_missing_keys(self):
        """Test error when size is missing required keys."""
        with pytest.raises(ValueError, match="must contain 'shortest_edge' and 'longest_edge' keys"):
            Glm4vImageProcessor(size={"height": 224, "width": 224})

    def test_size_with_shortest_edge(self):
        """Test size parameter with shortest_edge and longest_edge."""
        processor = Glm4vImageProcessor(
            size={"shortest_edge": 256 * 256, "longest_edge": 28 * 28 * 10000}
        )
        
        assert processor.size["shortest_edge"] == 256 * 256
        assert processor.size["longest_edge"] == 28 * 28 * 10000

    def test_resample_filter(self):
        """Test resample filter parameter."""
        from PIL import Image
        
        processor = Glm4vImageProcessor(resample=Image.BILINEAR)
        assert processor.resample == Image.BILINEAR

    def test_preprocess_single_image(self):
        """Test preprocessing a single image."""
        processor = Glm4vImageProcessor(do_resize=False)
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor.preprocess(image)
        
        assert "pixel_values" in result
        assert "image_grid_thw" in result

    def test_preprocess_list_of_images(self):
        """Test preprocessing a list of images."""
        processor = Glm4vImageProcessor(do_resize=False)
        
        images = [
            Image.new("RGB", (336, 336), color=(128, 128, 128)),
            Image.new("RGB", (336, 336), color=(64, 64, 64)),
        ]
        result = processor.preprocess(images)
        
        assert "pixel_values" in result
        assert "image_grid_thw" in result
        assert len(result["pixel_values"]) == 2

    def test_preprocess_with_resize(self):
        """Test preprocessing with resize enabled."""
        processor = Glm4vImageProcessor(
            do_resize=True,
            size={"shortest_edge": 224 * 224, "longest_edge": 28 * 28 * 10000},
        )
        
        image = Image.new("RGB", (672, 672), color=(128, 128, 128))
        result = processor.preprocess(image)
        
        assert "pixel_values" in result

    def test_preprocess_no_rescale(self):
        """Test preprocessing without rescaling."""
        processor = Glm4vImageProcessor(
            do_rescale=False,
            do_normalize=False,
        )
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor.preprocess(image)
        
        assert "pixel_values" in result

    def test_preprocess_no_normalize(self):
        """Test preprocessing without normalization."""
        processor = Glm4vImageProcessor(
            do_normalize=False,
        )
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor.preprocess(image)
        
        assert "pixel_values" in result

    def test_preprocess_grayscale_to_rgb(self):
        """Test preprocessing grayscale image with RGB conversion."""
        processor = Glm4vImageProcessor(
            do_convert_rgb=True,
        )
        
        image = Image.new("L", (336, 336), color=128)
        result = processor.preprocess(image)
        
        assert "pixel_values" in result

    def test_preprocess_without_rgb_conversion(self):
        """Test preprocessing without RGB conversion."""
        processor = Glm4vImageProcessor(
            do_convert_rgb=False,
        )
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor.preprocess(image)
        
        assert "pixel_values" in result

    def test_preprocess_return_dict_keys(self):
        """Test that preprocess returns expected dictionary keys."""
        processor = Glm4vImageProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor.preprocess(image)
        
        expected_keys = {"pixel_values", "image_grid_thw"}
        assert set(result.keys()) == expected_keys

    def test_get_number_of_image_patches(self):
        """Test get_number_of_image_patches method."""
        processor = Glm4vImageProcessor()
        
        num_patches = processor.get_number_of_image_patches(
            height=336,
            width=336,
        )
        
        assert isinstance(num_patches, int)
        assert num_patches > 0

    def test_patch_size_division(self):
        """Test that patch_size divides image dimensions."""
        processor = Glm4vImageProcessor(patch_size=14)
        
        num_patches = processor.get_number_of_image_patches(
            height=336,
            width=336,
        )
        
        expected_patches = (336 // 14) * (336 // 14)
        assert num_patches == expected_patches

    def test_different_image_sizes(self):
        """Test with different image sizes."""
        processor = Glm4vImageProcessor(patch_size=14)
        
        sizes = [
            (224, 224),
            (336, 336),
            (448, 448),
            (672, 336),
        ]
        
        for height, width in sizes:
            num_patches = processor.get_number_of_image_patches(
                height=height,
                width=width,
            )
            assert num_patches > 0

    def test_preprocess_with_kwargs(self):
        """Test preprocessing with additional kwargs."""
        processor = Glm4vImageProcessor()
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        
        result = processor.preprocess(
            image,
            do_resize=False,
            do_normalize=False,
        )
        
        assert "pixel_values" in result

    def test_preprocess_output_shape(self):
        """Test output shape of preprocessing."""
        processor = Glm4vImageProcessor(
            patch_size=14,
            temporal_patch_size=2,
            do_resize=False,
        )
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        result = processor.preprocess(image)

        pixel_values = result["pixel_values"]
        pv = pixel_values[0] if isinstance(pixel_values, list) else pixel_values
        assert len(pv.shape) >= 2

    def test_merge_size_affects_output(self):
        """Test that merge_size affects output dimensions."""
        processor_small = Glm4vImageProcessor(
            patch_size=14,
            merge_size=2,
        )
        
        processor_large = Glm4vImageProcessor(
            patch_size=14,
            merge_size=4,
        )
        
        image = Image.new("RGB", (336, 336), color=(128, 128, 128))
        
        result_small = processor_small.preprocess(image)
        result_large = processor_large.preprocess(image)

        pv_small = result_small["pixel_values"]
        pv_large = result_large["pixel_values"]
        n_small = len(pv_small[0]) if isinstance(pv_small, list) else len(pv_small)
        n_large = len(pv_large[0]) if isinstance(pv_large, list) else len(pv_large)
        assert n_small > n_large


class TestOpenAIClipConstants:
    """Test cases for OPENAI_CLIP_MEAN and OPENAI_CLIP_STD constants."""

    def test_mean_values(self):
        """Test OPENAI_CLIP_MEAN values."""
        assert len(OPENAI_CLIP_MEAN) == 3
        assert all(0.0 <= v <= 1.0 for v in OPENAI_CLIP_MEAN)

    def test_std_values(self):
        """Test OPENAI_CLIP_STD values."""
        assert len(OPENAI_CLIP_STD) == 3
        assert all(0.0 <= v <= 1.0 for v in OPENAI_CLIP_STD)

    def test_mean_std_shapes_match(self):
        """Test that mean and std have same length."""
        assert len(OPENAI_CLIP_MEAN) == len(OPENAI_CLIP_STD)
