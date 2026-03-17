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

---

## 关键：保证权重和输入一致的方法

PyTorch 和 MindSpore 的随机数生成器不同，即使设置相同种子，产生的权重也不一样。**解决方案：在 PyTorch 端生成权重和输入，然后复制到 MindSpore**。

### 1. 权重复制函数

```python
def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.
    
    This ensures both models have identical initial weights.
    """
    import mindspore as ms
    
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()
    
    # Get MindSpore parameters
    ms_params = {}
    for name, param in ms_model.get_parameters(expand=True):
        ms_params[name] = param
    
    # Copy weights
    for pt_name, pt_tensor in pt_state_dict.items():
        # Name mapping: PyTorch uses '.' separator, MindSpore might differ
        ms_name = pt_name  # Adjust if naming conventions differ
        
        if ms_name in ms_params:
            # Convert PyTorch tensor to numpy, then to MindSpore Parameter
            pt_numpy = pt_tensor.detach().numpy()
            ms_params[ms_name].set_data(ms.Tensor(pt_numpy))
        else:
            print(f"Warning: {ms_name} not found in MindSpore model")
```

### 2. 一致性测试（完整流程）

```python
class TestXxxConsistencyWithWeightCopy:
    """Consistency test with guaranteed identical weights."""
    
    def test_xxx_output_consistency_with_copied_weights(self):
        """Verify outputs match when weights and inputs are identical."""
        # Same config
        pt_config = PTConfig(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        ms_config = MSConfig(
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        
        # Step 1: Create PyTorch model with fixed seed
        torch.manual_seed(42)
        pt_model = pt_modeling.XxxModel(pt_config)
        pt_model.eval()
        
        # Step 2: Create MindSpore model (no seed needed, will copy weights)
        ms_model = ms_modeling.XxxModel(ms_config)
        
        # Step 3: Copy weights from PyTorch to MindSpore
        copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
        
        # Step 4: Generate input in PyTorch
        torch.manual_seed(123)  # Different seed for input
        batch_size, seq_len = 2, 16
        pt_input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))
        
        # Step 5: Convert input to MindSpore
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
        
        # Step 6: Forward pass
        with torch.no_grad():
            pt_out = pt_model(input_ids=pt_input_ids)
        ms_out = ms_model(input_ids=ms_input_ids)
        
        # Step 7: Compare outputs
        assert_allclose(
            pt_out.last_hidden_state,
            ms_out.last_hidden_state,
            rtol=1e-4,  # Tighter tolerance with identical weights
            atol=1e-4,
            msg="Output mismatch with identical weights"
        )
```

### 3. 简化版：直接构造固定输入

如果不复制权重，也可以构造**确定性的固定输入**，只比较 shape 或相对值：

```python
def test_xxx_with_fixed_input(self):
    """Test with manually fixed input values (no random)."""
    # Create simple fixed input: all ones, zeros, or sequential values
    batch_size, seq_len = 2, 16
    
    # Fixed input - all ones
    pt_input = torch.ones(batch_size, seq_len, dtype=torch.long)
    ms_input = mindspore.Tensor(np.ones((batch_size, seq_len), dtype=np.int32))
    
    # Or sequential values
    # pt_input = torch.arange(batch_size * seq_len).reshape(batch_size, seq_len)
    # ms_input = mindspore.Tensor(np.arange(batch_size * seq_len).reshape(batch_size, seq_len).astype(np.int32))
    
    with torch.no_grad():
        pt_out = pt_model(input_ids=pt_input)
    ms_out = ms_model(input_ids=ms_input)
    
    # Compare shapes (weights differ, so values will differ)
    assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
    
    # Or compare relative patterns (e.g., both should produce non-zero outputs)
    assert pt_out.last_hidden_state.abs().max() > 0
    assert ms_out.last_hidden_state.abs().max() > 0
```

### 4. 推荐策略

| 场景 | 方法 | 一致性要求 |
|------|------|----------|
| **精确数值对比** | 权重复制 + 相同输入 | 高（rtol=1e-4） |
| **功能验证** | 固定输入 + 比较 shape/模式 | 中（只验形状） |
| **快速调试** | 各自随机初始化 + 打印输出值 | 低（人工对比） |

### 5. 完整权重复制示例（含嵌套模块）

```python
def deep_copy_weights(pt_module, ms_module, prefix=""):
    """Recursively copy weights from PyTorch to MindSpore.
    
    Handles nested modules like:
    - encoder.layer.0.attention.qkv.weight -> encoder_layer_0_attention_qkv_weight
    """
    import mindspore as ms
    
    pt_state = pt_module.state_dict()
    
    for pt_name, pt_tensor in pt_state.items():
        full_name = f"{prefix}.{pt_name}" if prefix else pt_name
        
        # Try different name formats
        candidates = [
            full_name,                    # Original
            full_name.replace(".", "_"),  # Dot to underscore
            full_name.replace("encoder.layer.", "encoder_").replace(".", "_"),
        ]
        
        copied = False
        for ms_name in candidates:
            try:
                param = ms_module.get_parameter(ms_name)
                param.set_data(ms.Tensor(pt_tensor.detach().numpy()))
                copied = True
                break
            except:
                continue
        
        if not copied:
            print(f"Could not copy: {full_name}")
```

### 6. 使用状态字典保存/加载

另一种方式：保存 PyTorch 权重为 numpy，MindSpore 加载：

```python
def save_pytorch_weights_as_numpy(pt_model, save_dir):
    """Save PyTorch weights as numpy arrays for MindSpore to load."""
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    state_dict = pt_model.state_dict()
    for name, tensor in state_dict.items():
        np.save(os.path.join(save_dir, f"{name}.npy"), tensor.detach().numpy())

def load_numpy_weights_to_mindspore(ms_model, load_dir):
    """Load numpy weights into MindSpore model."""
    import os
    import mindspore as ms
    
    for name, param in ms_model.get_parameters(expand=True):
        npy_path = os.path.join(load_dir, f"{name}.npy")
        if os.path.exists(npy_path):
            param.set_data(ms.Tensor(np.load(npy_path)))
```

**要点总结**：
1. **不要在两端都使用随机种子** - 它们生成不同的序列
2. **只在 PyTorch 端生成权重和输入** - 使用 `torch.manual_seed()`
3. **复制权重到 MindSpore** - 通过 numpy 作为中介
4. **输入通过 `.numpy()` / `Tensor()` 转换** - 保证完全相同
5. **预期误差**：即使权重相同，由于算子实现差异，仍可能有微小误差（rtol=1e-4 左右）
