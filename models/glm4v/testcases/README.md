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

"""GLM-4V Test Suite

This directory contains comprehensive test cases for the GLM-4V model implementation.

## Directory Structure

```
testcases/
├── conftest.py              # Pytest configuration and fixtures
├── __init__.py              # Package initialization
├── README.md               # This file
├── test_configuration.py    # Tests for configuration classes
├── test_utils.py           # Tests for utility functions
├── test_image_processing.py # Tests for image processing
├── test_processing.py      # Tests for the processor
└── test_modular_glm4v.py  # Tests for modular components
```

## Running Tests

### Install Dependencies

```bash
pip install pytest torch numpy pillow
```

### Run All Tests

```bash
pytest testcases/ -v
```

### Run Specific Test File

```bash
pytest testcases/test_configuration.py -v
pytest testcases/test_utils.py -v
pytest testcases/test_image_processing.py -v
pytest testcases/test_processing.py -v
pytest testcases/test_modular_glm4v.py -v
```

### Run Specific Test Class

```bash
pytest testcases/test_configuration.py::TestGlm4vVisionConfig -v
pytest testcases/test_utils.py::TestActivationFunctions -v
pytest testcases/test_modular_glm4v.py::TestGlm4RotaryEmbedding -v
```

### Run Specific Test

```bash
pytest testcases/test_configuration.py::TestGlm4vVisionConfig::test_default_initialization -v
pytest testcases/test_utils.py::TestActivationFunctions::test_gelu_shape -v
```

### Run with Coverage

```bash
pytest testcases/ --cov=decoupling_code --cov-report=html
```

## Test Coverage

### Configuration Tests (`test_configuration.py`)

- `TestGlm4vVisionConfig`: Tests for vision model configuration
  - Default initialization
  - Custom initialization
  - Model type verification
  - Configuration serialization

- `TestGlm4vTextConfig`: Tests for text model configuration
  - Default initialization
  - Custom initialization
  - GQA/MQA/MHA configurations
  - Model type verification

- `TestGlm4vConfig`: Tests for unified configuration
  - Vision and text config integration
  - Default settings

### Utility Tests (`test_utils.py`)

- `TestPreTrainedConfig`: Configuration serialization
- `TestRopeParameters`: RoPE parameter handling
- `TestCache`: KV cache operations
- `TestDynamicCache`: Dynamic cache functionality
- `TestActivationFunctions`: Activation function tests
- `TestRotateHalf`: Rotation function tests
- `TestEagerAttentionForward`: Attention mechanism tests
- `TestCreateCausalMask`: Mask generation tests

### Image Processing Tests (`test_image_processing.py`)

- `TestSmartResize`: Smart resize function
  - Valid resize parameters
  - Aspect ratio preservation
  - Min/max pixel constraints
  - Error handling

- `TestGlm4vImageProcessor`: Image processor
  - Default initialization
  - Custom parameters
  - Image preprocessing
  - Multiple image handling
  - Output validation

### Processing Tests (`test_processing.py`)

- `TestBatchFeature`: Batch feature wrapper
  - Dictionary access
  - Attribute access
  - Value storage

- `TestGlm4vProcessor`: Main processor
  - Initialization
  - Text processing
  - Image processing
  - Tokenizer integration
  - Token replacement

### Modular Tests (`test_modular_glm4v.py`)

- `TestRotateHalf`: Rotation functions
- `TestApplyMultimodalRotaryPosEmb`: RoPE application
- `TestGlm4RotaryEmbedding`: RoPE embedding
- `TestGlm4MLP`: MLP module
- `TestGlm4RMSNorm`: RMS normalization
- `TestGlm4VisionMlp`: Vision MLP
- `TestGlm4vVisionPatchEmbed`: Patch embedding
- `TestGlm4vVisionRotaryEmbedding`: Vision RoPE
- `TestGlm4vVisionPatchMerger`: Patch merging
- `TestIntegration`: Integration tests

## Test Markers

- `@pytest.mark.unit`: Unit tests for individual components
- `@pytest.mark.slow`: Slow running tests (excluded by default with `-m "not slow"`)

## Writing New Tests

### Basic Test Structure

```python
import pytest
import torch

class TestNewComponent:
    def test_basic_functionality(self):
        """Test basic functionality of a component."""
        # Arrange
        x = torch.randn(2, 64)
        
        # Act
        result = your_function(x)
        
        # Assert
        assert result.shape == x.shape
        assert not torch.isnan(result).any()
```

### Using Fixtures

```python
class TestWithFixtures:
    def test_with_device(self, torch_device):
        """Test using configured device fixture."""
        x = torch.randn(4, 64, device=self.torch_device)
        assert x.device == self.torch_device
```

## Best Practices

1. **Test Isolation**: Each test should be independent
2. **Descriptive Names**: Use clear test method names
3. **Comprehensive Coverage**: Test edge cases and normal cases
4. **Fast Execution**: Keep tests fast and efficient
5. **Deterministic Results**: Avoid flaky tests with random seeds

## CI/CD Integration

Add to your CI pipeline:

```yaml
- name: Run Tests
  run: |
    pip install -q pytest torch
    pytest testcases/ -v --tb=short
```
