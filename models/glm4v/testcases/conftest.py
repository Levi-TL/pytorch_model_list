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

"""Test configuration for GLM-4V model test suite."""

import pytest
import torch


def pytest_configure(config):
    """Configure pytest with common settings."""
    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "unit: marks tests as unit tests"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )


def pytest_collection_modifyitems(config, items):
    """Modify test collection to add markers."""
    for item in items:
        if "test_" in item.name:
            if "integration" in item.name:
                item.add_marker(pytest.mark.integration)
            else:
                item.add_marker(pytest.mark.unit)


@pytest.fixture(scope="session")
def torch_device():
    """Provide a torch device for testing."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def torch_dtype():
    """Provide default torch dtype for testing."""
    return torch.float32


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
def patch_size():
    """Provide default patch size for testing."""
    return 14
