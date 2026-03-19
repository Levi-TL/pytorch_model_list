---
name: test-case-generation
description: Generate pytest test cases for decoupled PyTorch models and MindSpore-converted models. Use when creating tests for models in decoupling_code/ and mindspore_code/, or when asked to add test coverage for PyTorch→MindSpore conversion validation.
---

# 测试用例生成（解耦 + MindSpore 转换）

基于 `decoupling_code/` 和 `mindspore_code/` 生成完整测试套件，用于验证解耦正确性与 PyTorch/MindSpore 一致性。

---

## 产出结构

> ⚠️ **强制规范**：每个模型**仅生成 3 个测试文件**，放在 `models/<model>/test_case/`：

| # | 文件名 | 标记 | 说明 |
|---|--------|------|------|
| 1 | `test_<model>_modeling.py` | `@pytest.mark.pytorch` | 解耦后 PyTorch 模型测试（**包含 config 测试**） |
| 2 | `test_<model>_mindspore_modeling.py` | `@pytest.mark.mindspore` | 转换后的 MindSpore 模型测试（**包含 config 测试**） |
| 3 | `test_pytorch_mindspore_consistency.py` | `@pytest.mark.consistency` | PyTorch 与 MindSpore 输出一致性对比 |

**❌ 禁止行为**：
- 禁止生成单独的 `test_<model>_config.py` 文件
- 禁止生成单独的 `test_<model>_mindspore_config.py` 文件
- config 相关测试必须合并到 modeling 测试文件中（见下文）

**正确 vs 错误示例**：
```
✅ 正确：
  test_case/
  ├── test_bamba_modeling.py          (包含 config + modeling 测试)
  ├── test_bamba_mindspore_modeling.py (包含 config + modeling 测试)
  └── test_pytorch_mindspore_consistency.py

❌ 错误：
  test_case/
  ├── test_bamba_config.py            ← 多余的文件
  ├── test_bamba_modeling.py
  ├── test_bamba_mindspore_config.py  ← 多余的文件
  ├── test_bamba_mindspore_modeling.py
  └── test_pytorch_mindspore_consistency.py
```

---

## 通用模板（每个文件开头）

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
mint = pytest.importorskip("mindspore.mint")   # modeling 测试需要
# consistency 需要
# torch = pytest.importorskip("torch")
# mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_<model> import <Config>        # pytorch / consistency
from mindspore_code.configuration_<model> import <Config>         # mindspore / consistency
```

---

## 1. Modeling 测试（PyTorch）

**目的**：验证解耦后 PyTorch 模型可正常 forward，同时包含 config 相关测试。

**必须包含的测试**（在同一个文件中）：

### Config 测试（必须包含，不单独成文件）
- `test_<model>_config_default`: 验证默认配置值
- `test_<model>_config_custom`: 验证自定义配置
- `test_<model>_config_save_load`: 验证 save_pretrained / from_pretrained

### Modeling 测试
- `test_import_modeling_<model>`：`assert hasattr(modeling_xxx, "XxxModel")`
- `test_<model>_model_forward`: 主模型 forward，断言输出 shape
- `test_<model>_with_attention_mask`: 带 attention mask 的测试
- 其他视模型的特定功能测试

**示例代码结构**：
```python
@pytest.mark.pytorch
def test_bamba_config_default():
    """Config 测试合并到 modeling 文件"""
    config = BambaConfig()
    assert config.vocab_size == 128000

@pytest.mark.pytorch  
def test_bamba_model_forward():
    """Modeling 测试"""
    model = BambaModel(config)
    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape == (batch, seq, hidden)
```

**输入构造**：`torch.randint(0, vocab_size, (batch, seq))`、`torch.ones(batch, seq)`

---
## 2. Modeling 测试（MindSpore）

**目的**：验证转换后的 MindSpore 模型功能正确，同时包含 config 相关测试。

**必须包含的测试**（在同一个文件中）：

### Config 测试（必须包含，不单独成文件）
- `test_<model>_mindspore_config_default`: 验证 MindSpore 配置默认值
- `test_<model>_mindspore_config_creation`: 验证配置创建

### Modeling 测试
- `test_<model>_mindspore_model_forward`: 主模型 forward
- `test_<model>_mindspore_causal_lm`: 语言模型 head 测试
- 其他组件测试（MLP, Attention 等）

**示例代码结构**：
```python
@pytest.mark.mindspore
def test_bamba_mindspore_config_default():
    """Config 测试合并到 modeling 文件"""
    config = BambaConfig()
    assert config.vocab_size == 128000

@pytest.mark.mindspore
def test_bamba_mindspore_model_forward():
    """Modeling 测试"""
    model = BambaModel(config)
    outputs = model(input_ids)
    assert outputs.last_hidden_state.shape == (batch, seq, hidden)
```

**输入构造**：`mindspore.mint.randint(0, vocab_size, (batch, seq))` 等
---

## 3. 精度一致性测试（consistency）

**目的**：同一输入下，PyTorch 与 MindSpore 输出 shape 和 tensor 值一致。

### 3.1 标准方法（权重复制）

**关键问题**：PyTorch 和 MindSpore 的随机数生成器不同，即使相同种子也会产生不同权重。

**解决方案**：只在 PyTorch 端生成权重，然后复制到 MindSpore。

```python
# Step 1: PyTorch 端生成权重和输入
torch.manual_seed(42)
pt_model = pt_modeling.XxxModel(config)
pt_input = torch.randint(0, vocab_size, (2, 16))

# Step 2: 创建 MindSpore 模型（不初始化权重）
ms_model = ms_modeling.XxxModel(config)

# Step 3: 复制 PyTorch 权重到 MindSpore
for name, pt_tensor in pt_model.state_dict().items():
    ms_param = ms_model.get_parameter(name.replace(".", "_"))
    if ms_param is not None:
        ms_param.set_data(mindspore.Tensor(pt_tensor.numpy()))

# Step 4: 转换相同输入到 MindSpore
ms_input = mindspore.Tensor(pt_input.numpy().astype(np.int32))

# Step 5: 两端前向并比较
with torch.no_grad():
    pt_out = pt_model(pt_input)
ms_out = ms_model(ms_input)

# 使用更严格的容差（因为权重完全一致）
np.allclose(pt_out.numpy(), ms_out.asnumpy(), rtol=1e-4, atol=1e-4)
```

### 3.2 简化方法（仅比较 shape）

如果权重复制复杂，可以先只验证 shape：

```python
# 各自独立初始化
torch.manual_seed(42)
pt_model = pt_modeling.XxxModel(config)
ms_model = ms_modeling.XxxModel(config)

# 相同输入
pt_input = torch.randn(2, 16)
ms_input = mindspore.Tensor(pt_input.numpy())

with torch.no_grad():
    pt_out = pt_model(pt_input)
ms_out = ms_model(ms_input)

# 只比较 shape
assert pt_out.shape == tuple(ms_out.shape)
```

### 3.3 输入数据构造

| 来源 | PyTorch | MindSpore |
|------|---------|-----------|
| 随机整数 | `torch.randint(0, v, (b, s))` | `Tensor(pt_input.numpy())` |
| 随机浮点 | `torch.randn(b, s)` | `Tensor(pt_input.numpy())` |
| 固定值 | `torch.ones/zeros/full` | `mint.ones/zeros/full` 或转换 |

**要点**：
- 输入数据通过 `.numpy()` → `Tensor()` 转换，保证完全相同
- 权重通过 `state_dict()` 复制，保证完全相同
- 预期误差：rtol=1e-4 ~ 1e-2（算子实现差异）

详细代码见 `examples.md` 的「保证权重和输入一致的方法」章节。

---

## 命名与导入约定

| 项目 | PyTorch | MindSpore |
|------|---------|-----------|
| Config 导入 | `from decoupling_code.configuration_xxx import XxxConfig` | `from mindspore_code.configuration_xxx import XxxConfig` |
| Modeling 导入 | `from decoupling_code import modeling_xxx` | `from mindspore_code import modeling_xxx` |
| 模型类 | `modeling_xxx.XxxModel` | 同 |
| 测试类名 | `TestXxxConfig` / `TestXxxModelingImport` | `TestXxxConfigMS` / `TestXxxMindSporeModeling` |
| 方法名 | `test_xxx_forward_output_shape` | `test_xxx_construct_output_shape` |

模型名中带下划线（如 `blip_2`、`audio_spectrogram_transformer`）时，文件名与导入中的 `<model>` 使用实际名称。

---

## 自检清单

生成后必须确认：

### 文件数量检查（关键）
- [ ] **仅 3 个文件**，不多不少：
  1. `test_<model>_modeling.py`（pytorch）
  2. `test_<model>_mindspore_modeling.py`（mindspore）
  3. `test_pytorch_mindspore_consistency.py`（consistency）
- [ ] **无** `test_<model>_config.py` 文件
- [ ] **无** `test_<model>_mindspore_config.py` 文件

### 内容检查
- [ ] 每个文件有正确的 `pytestmark`（pytorch / mindspore / consistency）
- [ ] `sys.path.insert` 指向 `models/<model>/`（即 `test_case` 的父目录）
- [ ] **config 测试已合并到 modeling 文件中**（每个 modeling 文件开头有 config 测试）
- [ ] 小 config 用于 modeling 测试（如 `num_hidden_layers=2`）
- [ ] MindSpore 测试使用 `mint` 和 `tuple(shape)`，无 `torch`

### 快速验证命令
```bash
# 验证只有 3 个测试文件
ls models/<model>/test_case/test_*.py | wc -l  # 应该输出 3

# 验证没有 config 测试文件
ls models/<model>/test_case/*config*.py 2>/dev/null  # 应该无输出

# 运行测试
pytest models/<model>/test_case -m pytorch -v
pytest models/<model>/test_case -m mindspore -v
pytest models/<model>/test_case -m consistency -v
```

### 违规后的处理
如果发现自己生成了单独的 config 测试文件：
1. 立即停止
2. 删除多余的 config 测试文件
3. 将 config 测试代码合并到对应的 modeling 测试文件中
4. 重新运行自检清单

---

## 参考

- 完整示例：`models/bert/test_case/`
- 可复制片段：`examples.md`
- 转换流程与前置条件：`pytorch-mindspore-conversion` skill
- 更多模型：`models/blip_2/test_case/`、`models/bart/test_case/`
