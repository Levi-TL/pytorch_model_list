# MindSpore Bug 发现与诊断指南

本指南帮助你在 PyTorch→MindSpore 对比测试中识别和记录 MindSpore 框架本身的 Bug。

## 核心目标

通过**对比测试**发现 MindSpore 算子/层与 PyTorch 的行为差异，区分以下两类问题：

| 问题类型 | 责任方 | 修复方式 |
|---------|--------|---------|
| **转换错误** | 转换代码 | 修改 `mindspore_code/` 中的实现 |
| **MindSpore Bug** | MindSpore 框架 | 记录并报告给 MindSpore 团队 |

---

## 1. 诊断流程：一致性测试失败时

当 `test_pytorch_mindspore_consistency.py` 中的测试失败时，按以下步骤诊断：

### Step 1: 确认权重已正确复制

```python
# 在一致性测试中添加调试输出
copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)
print(f"权重复制: {copied}/{len(pt_model.state_dict())} 成功")
if missing:
    print(f"缺失参数: {missing[:3]}")
```

- **如果 copied < 总参数数的 80%** → 可能是**命名映射问题**（转换问题）
- **如果 copied >= 80% 但测试仍失败** → 可能是**MindSpore Bug**

### Step 2: 检查输入数据一致性

```python
# 验证输入完全相同
print(f"PyTorch input: {pt_input.shape}, mean={pt_input.mean():.6f}")
print(f"MindSpore input: {ms_input.shape}, mean={ms_input.asnumpy().mean():.6f}")
assert np.allclose(pt_input.numpy(), ms_input.asnumpy())
```

- **如果输入不同** → 数据转换问题（转换问题）
- **如果输入相同但输出不同** → 继续 Step 3

### Step 3: 逐层对比定位问题

将模型分解为子组件，逐层测试：

```python
# 示例：定位 BERT 哪一层出问题
def test_layer_by_layer():
    # 测试 Embeddings
    pt_emb_out = pt_model.embeddings(pt_input)
    ms_emb_out = ms_model.embeddings(ms_input)
    
    if not np.allclose(pt_emb_out.numpy(), ms_emb_out.asnumpy(), rtol=1e-2):
        print("❌ Embeddings 层有差异")
        return "embeddings"
    
    # 测试 Encoder Layer 0
    pt_enc_out = pt_model.encoder.layers[0](pt_emb_out)
    ms_enc_out = ms_model.encoder.layers[0](ms_emb_out)
    
    if not np.allclose(pt_enc_out.numpy(), ms_enc_out.asnumpy(), rtol=1e-2):
        print("❌ Encoder Layer 0 有差异")
        return "encoder_layer_0"
    
    return None
```

### Step 4: 最小复现测试

一旦定位到具体层，创建**最小复现示例**：

```python
# issue_repro_examples/issue_001_mindspore_layernorm_diff.py
"""
Issue: MindSpore LayerNorm 与 PyTorch 输出差异超过 1e-2
复现：在特定输入尺寸和 eps 参数下
"""

import torch
import mindspore
import numpy as np

# 固定输入
x_np = np.random.randn(2, 16, 64).astype(np.float32)

# PyTorch
x_pt = torch.tensor(x_np)
ln_pt = torch.nn.LayerNorm(64, eps=1e-12)
out_pt = ln_pt(x_pt)

# MindSpore
x_ms = mindspore.Tensor(x_np)
ln_ms = mindspore.nn.LayerNorm((64,), epsilon=1e-12)
out_ms = ln_ms(x_ms)

# 对比
max_diff = np.max(np.abs(out_pt.detach().numpy() - out_ms.asnumpy()))
print(f"Max diff: {max_diff}")  # 如果 > 1e-3，可能是 MindSpore 精度问题
```

---

## 2. 区分转换错误 vs MindSpore Bug

### 2.1 典型的转换错误（需修改 mindspore_code）

| 症状 | 原因 | 修复 |
|-----|------|------|
| `AttributeError: 'XXX' has no attribute 'yyy'` | API 名映射错误 | 检查 `mint.xxx` 或 `nn.xxx` 用法 |
| `Shape mismatch` | 维度顺序/广播规则差异 | 调整 `transpose`, `reshape`, `expand_dims` |
| `TypeError: unsupported operand type` | 类型转换问题 | 显式转换 `astype(...)` |
| `grad` 相关错误 | MindSpore 不需要 `requires_grad` | 移除相关代码 |
| `device` 相关错误 | MindSpore 无 `device` 概念 | 移除 `.to(device)`, `.cuda()` 等 |

### 2.2 典型的 MindSpore Bug（需记录并报告）

| 症状 | 可能原因 | 验证方式 |
|-----|---------|---------|
| **相同输入/权重，输出差异 > 1e-2** | 算子实现差异 | 创建最小复现，对比单算子输出 |
| **特定形状/参数下崩溃** | 边界情况未处理 | 测试不同输入尺寸 |
| **数值不稳定（inf/nan）** | 数值精度/初始化差异 | 检查中间层输出分布 |
| **与 PyTorch 数学定义不一致** | 公式实现差异 | 查阅双方文档对比 |
| **随机性不可控** | `set_seed` 不生效 | 多次运行对比输出 |

---

## 3. 记录 MindSpore Bug 的格式

当确认是 MindSpore Bug 时，在 `issue_list.md` 中记录：

```markdown
## Issue #XXX: [简要描述]

**状态**: 待验证 / 已确认 / 已修复

**现象**: [具体描述差异行为]

**复现文件**: `issue_repro_examples/issue_XXX_*.py`

**对比结果**:
- PyTorch 输出: [值或范围]
- MindSpore 输出: [值或范围]
- 最大差异: [数值]

**影响范围**: [哪些模型/算子受影响]

**临时 workaround**: [如何在转换代码中规避]

**参考链接**: [MindSpore Issue 链接]
```

---

## 4. 创建最小复现示例的模板

```python
#!/usr/bin/env python3
"""
Issue #: [标题]
组件: [算子/层名]
状态: 待确认

描述:
[详细描述问题现象]

复现步骤:
1. 运行此脚本
2. 观察输出差异

预期: 差异 < 1e-4
实际: 差异 > 1e-2
"""

import numpy as np
import torch
import mindspore

# 固定种子确保可重复
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
mindspore.set_seed(SEED)

# 构造输入
INPUT_SHAPE = (2, 16, 64)  # [batch, seq, hidden]
input_np = np.random.randn(*INPUT_SHAPE).astype(np.float32)

def test_pytorch():
    """PyTorch 实现"""
    x = torch.tensor(input_np)
    # [添加 PyTorch 代码]
    return output.detach().numpy()

def test_mindspore():
    """MindSpore 实现"""
    x = mindspore.Tensor(input_np)
    # [添加 MindSpore 代码]
    return output.asnumpy()

def compare():
    """对比输出"""
    out_pt = test_pytorch()
    out_ms = test_mindspore()
    
    print(f"PyTorch output shape: {out_pt.shape}")
    print(f"MindSpore output shape: {out_ms.shape}")
    
    max_diff = np.max(np.abs(out_pt - out_ms))
    mean_diff = np.mean(np.abs(out_pt - out_ms))
    
    print(f"Max difference: {max_diff:.6e}")
    print(f"Mean difference: {mean_diff:.6e}")
    
    # 输出前5个值对比
    print(f"\nFirst 5 values:")
    print(f"  PyTorch:   {out_pt.flat[:5]}")
    print(f"  MindSpore: {out_ms.flat[:5]}")
    
    # 判定
    if max_diff > 1e-3:
        print("\n❌ 差异超过阈值 (1e-3)，可能是 MindSpore Bug")
    else:
        print("\n✅ 差异在可接受范围内")
    
    return max_diff

if __name__ == "__main__":
    compare()
```

---

## 5. 调试检查清单

当一致性测试失败时，按此清单排查：

### 权重检查
- [ ] PyTorch 和 MindSpore 参数量是否相同？
- [ ] 权重复制是否成功（copied >= 80%）？
- [ ] 复制的权重形状是否匹配？

### 输入检查
- [ ] 输入数据是否完全相同（numpy 转换）？
- [ ] 数据类型是否一致（float32）？
- [ ] 是否有特殊的预处理差异？

### 模型行为检查
- [ ] 单算子（如 LayerNorm, Linear）输出是否一致？
- [ ] 单层（如 Transformer Layer）输出是否一致？
- [ ] 完整模型输出是否一致？

### 数值特征检查
- [ ] 输出分布是否合理（无 nan/inf）？
- [ ] 梯度（如有）是否正常？
- [ ] 不同随机种子是否表现一致？

---

## 6. 实用调试代码片段

### 6.1 快速对比两个 tensor

```python
def quick_compare(pt_tensor, ms_tensor, name="output"):
    """快速对比 PyTorch 和 MindSpore tensor"""
    pt_np = pt_tensor.detach().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    print(f"\n=== {name} 对比 ===")
    print(f"形状: PT={pt_np.shape}, MS={ms_np.shape}")
    print(f"均值: PT={pt_np.mean():.6f}, MS={ms_np.mean():.6f}")
    print(f"标准差: PT={pt_np.std():.6f}, MS={ms_np.std():.6f}")
    
    max_diff = np.max(np.abs(pt_np - ms_np))
    mean_diff = np.mean(np.abs(pt_np - ms_np))
    print(f"最大差异: {max_diff:.6e}")
    print(f"平均差异: {mean_diff:.6e}")
    
    # 定位最大差异位置
    max_idx = np.unravel_index(np.argmax(np.abs(pt_np - ms_np)), pt_np.shape)
    print(f"最大差异位置: {max_idx}")
    print(f"该位置 PT={pt_np[max_idx]:.6f}, MS={ms_np[max_idx]:.6f}")
    
    return max_diff
```

### 6.2 保存失败案例用于分析

```python
def save_failure_case(pt_input, ms_input, pt_output, ms_output, save_dir="/tmp/failures"):
    """保存失败案例以便深度分析"""
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(f"{save_dir}/input.npy", pt_input.numpy())
    np.save(f"{save_dir}/pt_output.npy", pt_output.detach().numpy())
    np.save(f"{save_dir}/ms_output.npy", ms_output.asnumpy())
    
    # 保存权重
    if hasattr(pt_input, '_model'):
        torch.save(pt_input._model.state_dict(), f"{save_dir}/pt_weights.pth")
    
    print(f"失败案例已保存到 {save_dir}")
```

---

## 7. 报告 MindSpore Bug 的流程

1. **确认**: 通过最小复现示例确认问题
2. **记录**: 在 `issue_list.md` 中添加条目
3. **分类**: 标记为 `mindspore-bug` 类型
4. **临时规避**: 在转换代码中添加 workaround（如调整 eps、使用替代实现）
5. **上报**: 向 MindSpore 社区提交 Issue（提供复现脚本）
6. **跟踪**: 更新 `issue_list.md` 中的修复状态

---

## 参考

- `issue_repro_examples/` - 最小复现示例存放目录
- `issue_list.md` - MindSpore 问题登记表
- `models/<model>/test_case/test_pytorch_mindspore_consistency.py` - 一致性测试实现
