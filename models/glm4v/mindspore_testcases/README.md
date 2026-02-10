# GLM4v MindSpore Test Suite

This directory contains pytest test cases for the GLM4v MindSpore implementation, designed to be consistent with the PyTorch test suite.

## Directory Structure

```
mindspore_testcases/
├── __init__.py              # Test package initialization
├── conftest.py              # Pytest configuration and fixtures
├── test_configuration.py    # Tests for configuration_glm4v.py
├── test_utils.py           # Tests for utils.py
├── test_modular_glm4v.py   # Tests for modular_glm4v.py
├── test_image_processing.py # Tests for image_processing_glm4v.py
└── test_processing.py      # Tests for processing_glm4v.py
```

## Test Coverage

### test_configuration.py
- `TestGlm4vVisionConfig`: Tests for vision model configuration
- `TestGlm4vTextConfig`: Tests for text model configuration
- `TestGlm4vConfig`: Tests for unified model configuration

### test_utils.py
- `TestPreTrainedConfig`: Tests for base configuration class
- `TestRopeParameters`: Tests for RoPE parameters
- `TestCache` / `TestDynamicCache`: Tests for KV cache implementation
- `TestActivationFunctions`: Tests for activation functions (gelu, silu, relu, selu)
- `TestRotateHalf`: Tests for rotation utilities

### test_modular_glm4v.py
- `TestRotateHalf` / `TestRotateHalfLLM`: Tests for rotation functions
- `TestApplyMultimodalRotaryPosEmb`: Tests for RoPE application
- `TestGlm4RotaryEmbedding`: Tests for rotary embedding
- `TestGlm4MLP` / `TestGlm4VisionMlp`: Tests for MLP modules
- `TestGlm4RMSNorm` / `TestGlm4vRMSNorm`: Tests for RMS normalization
- `TestGlm4vVisionPatchEmbed`: Tests for patch embedding
- `TestGlm4vVisionRotaryEmbedding`: Tests for vision rotary embedding
- `TestGlm4vVisionPatchMerger`: Tests for patch merging
- `TestIntegration`: Integration tests

### test_image_processing.py
- `TestSmartResize`: Tests for smart image resizing
- `TestGLM4VImageProcessorName`: Tests for processor constants

### test_processing.py
- `TestBatchFeature`: Tests for batch feature wrapper
- `TestGlm4vProcessor`: Tests for the main processor class

## Running Tests

```bash
# Install dependencies
pip install mindspore pytest

# Run all tests
pytest mindspore_testcases/ -v

# Run specific test file
pytest mindspore_testcases/test_configuration.py -v

# Run specific test class
pytest mindspore_testcases/test_utils.py::TestCache -v

# Run with coverage
pytest mindspore_testcases/ --cov=mindspore_code
```

## Test Framework

- **Framework**: pytest
- **Assertions**: Standard pytest assertions
- **Skipping**: Tests automatically skip if MindSpore is not installed
- **Fixtures**: Reusable fixtures defined in `conftest.py`

## Consistency with PyTorch Tests

The MindSpore test suite is designed to mirror the structure and coverage of the PyTorch test suite:

1. **Same test class names**: Both suites use identical test class names
2. **Same test methods**: Test methods are aligned between the two suites
3. **Same coverage**: Both suites test the same functionality
4. **Consistent naming**: Test files follow the same naming convention

## Key Differences from PyTorch Tests

1. **Import handling**: Uses `HAS_MINDSPORE` flag to skip tests when MindSpore is not available
2. **Tensor operations**: Uses MindSpore tensor operations instead of PyTorch
3. **Device handling**: Uses MindSpore device abstraction
4. **Skip decorators**: Uses `@pytest.mark.skipif` for conditional test skipping
