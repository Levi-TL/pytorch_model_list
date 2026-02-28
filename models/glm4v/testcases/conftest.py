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


def _get_torch_device() -> torch.device:
    """
    Return the device used in tests.

    Priority:
    1. If TEST_DEVICE env var is set to 'npu' / 'cuda' / 'cpu', try that first.
    2. Otherwise, prefer NPU (if torch.npu is available) > CUDA > CPU.
    """
    import os

    requested = os.getenv("TEST_DEVICE", "").lower()

    # Explicitly requested device via env
    if requested == "npu":
        if hasattr(torch, "npu") and torch.npu.is_available():
            return torch.device("npu")
        raise RuntimeError("TEST_DEVICE=npu but torch.npu is not available.")
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("TEST_DEVICE=cuda but CUDA is not available.")
    if requested == "cpu":
        return torch.device("cpu")

    # Auto-detect: NPU > CUDA > CPU
    if hasattr(torch, "npu") and torch.npu.is_available():
        return torch.device("npu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@pytest.fixture(scope="session")
def torch_device():
    """Provide a torch device for testing (CPU / CUDA / NPU)."""
    return _get_torch_device()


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
