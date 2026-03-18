---
name: pytorch-mindspore-debugging
description: Debug PyTorch vs MindSpore consistency test failures. Use when tests fail to identify whether the issue is weight copy, conversion error, or MindSpore framework bug.
---

# PyTorch-MindSpore 调试指南

快速排查一致性测试失败问题。

## 调试流程

```
测试失败
  ↓
Step 1: 检查权重复制率
  ↓ (< 100%) → 修复命名映射
  ↓ (= 100%)
Step 2: 逐层定位差异层
  ↓
Step 3: 单算子验证
  ↓
判定问题类型
```

---

## Step 1: 检查权重复制

**添加 verbose 输出**:
```python
copied, missing = copy_weights(pt_model, ms_model, verbose=True)
# copied < 100% → 进入 Step 2
# copied = 100% → 进入 Step 3
```

**常见命名映射**:
| PyTorch | MindSpore | 修复方法 |
|---------|-----------|---------|
| `layer.0.weight` | `layer_0_weight` | `.` → `_` |
| `squeeze_excite.expand` | `squeeze_excite.expand_conv` | `expand` → `expand_conv` |
| `vision_model.encoder` | `vision_encoder` | 移除 `_model` |

**调试参数名**:
```python
# 打印对比参数名
pt_names = list(pt_model.state_dict().keys())
ms_names = [p.name for p in ms_model.get_parameters()]
for name in pt_names[:20]:
    match = "✅" if name.replace(".", "_") in ms_names else "❌"
    print(f"{match} {name}")
```

---

## Step 2: 逐层定位

**二分法查找问题层**:
```python
# 逐层测试，找到失败的层
for i, layer in enumerate(model.layers):
    try:
        x = layer(x)
        print(f"Layer {i}: ✅")
    except Exception as e:
        print(f"Layer {i}: ❌ {e}")
        break  # 找到问题层
```

---

## Step 3: 单算子验证

**判定是否 MindSpore Bug**:
```python
# 相同输入测试单个算子
x_np = np.random.randn(2, 16, 64).astype(np.float32)

# PyTorch
out_pt = torch.nn.LayerNorm(64)(torch.tensor(x_np))

# MindSpore
out_ms = mindspore.nn.LayerNorm((64,))(mindspore.Tensor(x_np))

# 对比
diff = np.max(np.abs(out_pt.numpy() - out_ms.asnumpy()))
# diff > 1e-3 → 可能是 MindSpore Bug
```

---

## 问题类型判定

| 类型 | 特征 | 修复位置 |
|-----|------|---------|
| **权重复制** | copied < 100%，命名不匹配 | 测试代码命名映射 |
| **转换错误** | API 名/参数/类型错误 | `mindspore_code/` |
| **测试框架** | 输入数据不一致 | 测试代码 |
| **MindSpore Bug** | 单算子验证失败，PyTorch 正常 | `issue_list.md` |

---

## 异常速查表

| 异常 | 原因 | 解决 |
|-----|------|------|
| `TypeError` | 类型不匹配 | 检查 `dtype`，使用 `float32` |
| `ValueError: shape` | 维度不一致 | 检查 `shape`，对比 PyTorch |
| `AttributeError` | API 名错误 | 查 MindSpore 文档 |
| `Segmentation fault` | 内存/边界 | 尝试小输入 |
| 输出 `nan`/`inf` | 数值溢出 | 检查 `dtype`，使用 `float64` 测试 |
| 数值差异大 (>1e-2) | 权重未复制 | 检查 `copy_weights` |

---

## 参考模板

- `issue_repro_examples/TEMPLATE_issue_reproduction.py` - 复现脚本
- `models/align/test_case/debug_alignment.py` - 排查示例
