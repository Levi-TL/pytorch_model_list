# 测试用例示例片段

生成测试时可直接参考以下模式，按模型类型替换类名与字段。

---

## 通用模板（每个测试文件开头）

```python
# <Model> <type> tests

import sys
import os

import pytest

pytestmark = pytest.mark.<pytorch|mindspore|consistency>

# PyTorch 文件
import torch
# MindSpore 文件
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")
# consistency 需要两者
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_<model> import <Config> as PTConfig
from mindspore_code.configuration_<model> import <Config> as MSConfig
from decoupling_code import modeling_<model> as pt_modeling
from mindspore_code import modeling_<model> as ms_modeling


RANDOM_SEED = 42
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_mindspore_seed(seed=RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)
```

---

## PyTorch Modeling 测试（固定权重 + 确定性输入）

```python
class TestXxxModel:
    """PyTorch tests with fixed weights and deterministic inputs."""
    
    def test_xxx_model_forward_output_values(self):
        """Test with fixed seed - records output values for reference."""
        set_torch_seed()
        
        config = Config(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = modeling_xxx.XxxModel(config)
        model.eval()
        
        # Deterministic input (not random values)
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        with torch.no_grad():
            out = model(input_ids=input_ids)
        
        # Shape validation
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        
        # Record first few output values for comparison
        first_output = out.last_hidden_state[0, 0, :5].numpy()
        print(f"XxxModel - First 5 outputs: {first_output}")
```

---

## MindSpore Modeling 测试（对应实现）

```python
class TestXxxModelMS:
    """MindSpore tests - mirror of PyTorch tests."""
    
    def test_xxx_model_construct_output_values(self):
        """Test with fixed seed - output should match PyTorch if seeds aligned."""
        set_mindspore_seed()
        
        config = Config(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = modeling_xxx.XxxModel(config)
        
        # Same deterministic input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        
        out = model(input_ids=input_ids)
        
        # Shape validation (tuple for MindSpore)
        assert tuple(out.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)
        
        # Record output values
        first_output = out.last_hidden_state[0, 0, :5].asnumpy()
        print(f"XxxModel MS - First 5 outputs: {first_output}")
```

---

## 精度一致性测试（精确数值比较）

```python
def assert_allclose(pt_tensor, ms_tensor, rtol=RTOL, atol=ATOL, msg=""):
    """Compare PyTorch and MindSpore tensors numerically."""
    pt_np = pt_tensor.detach().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    assert pt_np.shape == ms_np.shape, f"Shape mismatch: {pt_np.shape} vs {ms_np.shape}"
    
    allclose = np.allclose(pt_np, ms_np, rtol=rtol, atol=atol)
    if not allclose:
        max_diff = np.max(np.abs(pt_np - ms_np))
        mean_diff = np.mean(np.abs(pt_np - ms_np))
        print(f"Max diff: {max_diff}, Mean diff: {mean_diff}")
    
    assert allclose, f"Values differ (rtol={rtol}, atol={atol}): {msg}"


class TestXxxConsistency:
    """Consistency tests comparing PyTorch and MindSpore outputs."""
    
    def test_xxx_model_output_consistency(self):
        """Verify outputs match when using same seed and input."""
        # Same config for both
        pt_config = PTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        ms_config = MSConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        
        # Initialize with same seed
        set_torch_seed()
        pt_model = pt_modeling.XxxModel(pt_config)
        pt_model.eval()
        
        set_mindspore_seed()
        ms_model = ms_modeling.XxxModel(ms_config)
        
        # Same input
        batch_size, seq_len = 2, 16
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
        
        # Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids)
        
        # Numerical comparison (not just shape)
        assert_allclose(
            pt_out.last_hidden_state,
            ms_out.last_hidden_state,
            msg="XxxModel last_hidden_state"
        )
```

---

## 低层组件测试示例（如 Embedding）

```python
class TestXxxEmbeddings:
    """Test low-level components with fixed weights."""
    
    def test_embeddings_forward_values(self):
        """Test embeddings layer with deterministic input."""
        set_torch_seed()
        
        config = Config(hidden_size=64, vocab_size=1000)
        embeddings = modeling_xxx.XxxEmbeddings(config)
        embeddings.eval()
        
        # Fixed input
        input_ids = torch.randint(0, config.vocab_size, (2, 16))
        
        with torch.no_grad():
            out = embeddings(input_ids)
        
        assert out.shape == (2, 16, config.hidden_size)
        
        # Record values
        first_output = out[0, 0, :5].numpy()
        print(f"Embeddings - First 5 outputs: {first_output}")
```

---

## 带 Attention Mask 的测试

```python
def test_xxx_model_with_attention_mask(self):
    """Test model with attention mask."""
    set_torch_seed()
    
    config = Config(
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
    )
    model = modeling_xxx.XxxModel(config)
    model.eval()
    
    batch_size, seq_len = 2, 16
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
    attention_mask = torch.ones(batch_size, seq_len)
    attention_mask[0, 8:] = 0  # Mask out second half of first sequence
    
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    
    assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
    
    # Check that masked positions have different values
    first_output = out.last_hidden_state[0, 0, :5].numpy()
    print(f"With attention_mask - First 5 outputs: {first_output}")
```

---

## 完整文件结构示例

```
models/<model>/test_case/
├── __init__.py
├── test_<model>_modeling.py           # PyTorch tests
├── test_mindspore_modeling.py         # MindSpore tests
└── test_pytorch_mindspore_consistency.py  # Value comparison
```

---

## 运行测试

```bash
# Run specific test suites
pytest models/<model>/test_case -m pytorch -v
pytest models/<model>/test_case -m mindspore -v
pytest models/<model>/test_case -m consistency -v

# Run all tests
pytest models/<model>/test_case -v
```
