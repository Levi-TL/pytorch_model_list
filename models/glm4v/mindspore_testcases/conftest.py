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

"""Pytest configuration and fixtures for GLM4v MindSpore tests."""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    import mindspore
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE =


@pytest.fixture(scope="session")
def ms_device():
    """Provide a MindSpore device for testing."""
    if not HAS_MINDSPORE:
        pytest.skip("MindSpore is not installed")
    return "cpu"


@pytest.fixture
def batch_size():
    """Provide default batch size for testing."""
    return 2


@pytest.fixture
def seq_length():
    """Provide default sequence length for testing."""
    return 128


@pytest.fixture
def image_size():
    """Provide default image size for testing."""
    return 336


@pytest.fixture
def hidden_size():
    """Provide default hidden size for testing."""
    return 1536


@pytest.fixture
def num_heads():
    """Provide default number of attention heads."""
    return 12


@pytest.fixture
def head_dim():
    """Provide default head dimension."""
    return 128
