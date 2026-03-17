---
name: test-case-generation
description: Generate pytest test cases for decoupled PyTorch models and MindSpore-converted models. Use when creating tests for models in decoupling_code/ and mindspore_code/, or when asked to add test coverage for PyTorch→MindSpore conversion validation.
---

# 测试用例生成（解耦 + MindSpore 转换）

基于 `decoupling_code/` 和 `mindspore_code/` 生成完整测试套件，用于验证解耦正确性与 PyTorch/MindSpore 一致性。

---

## 产出结构

每个模型必须包含 **5 个测试文件**，放在 `models/<model>/test_case/`：

| # | 文件名 | 标记 | 说明 |
|---|--------|------|------|
| 1 | `test_<model>_modeling.py` | pytorch | 解耦后 PyTorch 模型测试 |
| 2 | `test_mindspore_modeling.py` | mindspore model| 转换后的mindspore模型测试 |
| 3 | `test_pytorch_mindspore_consistency.py` | consistency | 同样输入，验证输出值是否一致 |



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

**目的**：验证解耦后 PyTorch 模型可正常 forward， 给出确定性的tensor输入， 校验其输出的tensor值是否与预期一致。

**步骤**：
1. 列出主模型类（如 `BertModel`、`BertForMaskedLM`）
2. `test_import_modeling_<model>`：`assert hasattr(modeling_xxx, "XxxModel")` 等
3. 每个主类至少一个 `test_xxx_forward_output`：
   - 用小 config（`hidden_size=256, num_layers=2` 等）减小计算量
   - `model.eval()`，`with torch.no_grad(): out = model(...)`
   - 断言 `out.xxx.shape == (batch, seq, hidden)` 等
4. 视模型增加：`test_xxx_with_attention_mask`、`test_xxx_with_token_type_ids` 等

**输入构造**：`torch.randint(0, vocab_size, (batch, seq))`、`torch.ones(batch, seq)` 等

---
## 2. Modeling 测试（Mindspore）

**目的**：转换后的MIndSpore模型参考pytorch用例实现，验证功能是否正确，输出shape是否符合预期

**步骤**：
1. 列出主模型类（如 `BertModel`、`BertForMaskedLM`）
2. `test_mIndspore_modeling_<model>`：`assert hasattr(modeling_xxx, "XxxModel")` 等
3. 每个主类至少一个 `test_xxx_forward_output`：
   - 用小 config（`hidden_size=256, num_layers=2` 等）减小计算量
   - `model.eval()`执行正向
   - 断言 `out.xxx.shape == (batch, seq, hidden)` 等
4. 视模型增加：`test_xxx_with_attention_mask`、`test_xxx_with_token_type_ids` 等

**输入构造**：`mindspore.mint.randint(0, vocab_size, (batch, seq))`、`mindspore.mint.ones(batch, seq)` 等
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

- [ ] 5 个文件齐全
- [ ] 每个文件有正确的 `pytestmark`（pytorch / mindspore / consistency）
- [ ] `sys.path.insert` 指向 `models/<model>/`（即 `test_case` 的父目录）
- [ ] 小 config 用于 modeling 测试（如 `num_hidden_layers=2`）
- [ ] MindSpore 测试使用 `mint` 和 `tuple(shape)`，无 `torch`

运行：

```bash
pytest models/<model>/test_case -m pytorch -v
pytest models/<model>/test_case -m mindspore -v
pytest models/<model>/test_case -m consistency -v
```

---

## 参考

- 完整示例：`models/bert/test_case/`
- 可复制片段：`examples.md`
- 转换流程与前置条件：`pytorch-mindspore-conversion` skill
- 更多模型：`models/blip_2/test_case/`、`models/bart/test_case/`
