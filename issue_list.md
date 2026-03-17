# MindSpore 框架约束或问题清单

本文档记录 PyTorch→MindSpore 迁移过程中发现的、属于 **MindSpore 框架本身** 的约束或潜在问题。

分类：
- **确认**: 已通过最小复现验证，确属 MindSpore 问题
- **待验证**: 需要进一步验证是否属于框架问题
- **已修复**: MindSpore 新版本已修复

---

## Issue #001: MindSpore LayerNorm 数值精度差异（示例条目）

**状态**: 待验证 ⏳ / 已排除 ✅

**组件**: `mindspore.nn.LayerNorm`

---

### 1. 原始用例（疑似失败场景）

**测试文件**: `models/bert/test_case/test_pytorch_mindspore_consistency.py::TestBertEmbeddingsConsistency`

**运行命令**:
```bash
pytest models/bert/test_case/test_pytorch_mindspore_consistency.py -v -m consistency
```

**初始观察现象**:
完整 BERT 模型一致性测试失败，输出差异超过 rtol=1e-2，怀疑 LayerNorm 层有问题。

---

### 2. 报错信息/差异分析

**完整模型测试失败信息**:
```
AssertionError: Tensor values differ (rtol=0.01, atol=0.01): BertEmbeddings output
Max diff: 0.015678, Mean diff: 0.004567
```

**差异分析**:
- 单算子测试（见下方）显示 LayerNorm 本身无问题
- 推测完整模型的差异来自其他算子或权重复制不完整

---

### 3. 拆解细化后的用例

#### 3.1 逐层定位结果

| 组件 | 测试文件 | 结果 | 最大差异 |
|-----|---------|------|---------|
| 完整 BERT 模型 | `test_bert_model_consistency` | ❌ | 1.5e-2 |
| BertEmbeddings | `test_bert_embeddings_consistency` | ❌ | 1.5e-2 |
| → LayerNorm 单算子 | `issue_001_layernorm_precision.py` | ✅ | 4.8e-7 |

**定位结论**: 
单算子测试通过，说明 **LayerNorm 本身无问题**。完整模型的差异来自：
1. 权重复制可能不完整
2. 或其他算子（如 Linear、GELU）的累积误差

#### 3.2 最小复现脚本

**文件**: `issue_repro_examples/issue_001_layernorm_precision.py`

**复现命令**:
```bash
python issue_repro_examples/issue_001_layernorm_precision.py
```

**复现结果**:
```
【差异分析】
  最大绝对差异: 4.768372e-07
  平均绝对差异: 3.274182e-08
  最大相对差异: 4.485832e-05

【容差判定】
  ✅ 通过 严格 (rtol=1e-4): max_diff=4.7684e-07
  ✅ 通过 中等 (rtol=1e-3): max_diff=4.7684e-07
  ✅ 通过 宽松 (rtol=1e-2): max_diff=4.7684e-07

【结论】
  ✅ 差异在严格容差内，数值一致性良好
  说明：LayerNorm 单算子实现正确，之前完整模型的差异来自其他原因
```

**结论**: 
该问题 **非 MindSpore LayerNorm Bug**，需继续排查：
- 检查权重复制完整性
- 逐层测试定位真正的差异源

---

### 4. 经验总结

**本条目作为示例展示**:
1. 如何记录从完整模型测试失败 → 单算子验证的过程
2. 即使最初怀疑某组件，拆解验证后可能排除该组件
3. 记录完整的排查过程，避免重复工作

**下一步行动**:
- 继续排查 BERT 模型的其他组件
- 完善权重复制函数，确保 100% 参数复制
- 更新测试以显示复制失败的参数名

---

## 使用模板

发现新问题时，复制以下模板添加：

```markdown
## Issue #XXX: [标题]

**状态**: 待验证 ⏳ / 确认 ✅ / 已修复 ✅

**组件**: `mindspore.xxx.xxx`

---

### 1. 原始用例（失败场景）

**测试文件**: `models/<model>/test_case/test_pytorch_mindspore_consistency.py::TestXXX`

**运行命令**:
```bash
pytest models/<model>/test_case/test_pytorch_mindspore_consistency.py::TestXXX -v
```

**失败信息**:
```
AssertionError: Tensor values differ (rtol=0.01, atol=0.01): XXX output
Max diff: 0.045678, Mean diff: 0.012345
```

**现象描述**:
[完整模型测试时，PyTorch 和 MindSpore 输出差异超过容差]

---

### 2. 报错信息/差异分析

**权重复制状态**:
- 复制成功: 45/50 参数
- 缺失参数: ["encoder.layer.3.xxx.weight", ...]

**输入数据验证**:
- PyTorch 输入: shape=(2, 16, 64), mean=0.001234
- MindSpore 输入: shape=(2, 16, 64), mean=0.001234
- 输入一致性: ✅ 通过

**输出对比**:
| 指标 | PyTorch | MindSpore | 差异 |
|-----|---------|-----------|------|
| mean | 0.123456 | 0.145678 | 0.022222 |
| std | 0.987654 | 0.876543 | 0.111111 |
| max | 2.345678 | 2.567890 | 0.222212 |

**最大差异位置**: (batch=1, seq=8, hidden=32)
- PyTorch 值: 1.234567
- MindSpore 值: 1.456789

---

### 3. 拆解细化后的用例

#### 3.1 逐层定位结果

| 层级 | 测试 | 结果 | 差异 |
|-----|------|------|------|
| Embeddings | `test_embeddings_consistency` | ✅ | 1e-6 |
| Encoder Layer 0-2 | `test_encoder_layers_0_2` | ✅ | 1e-5 |
| Encoder Layer 3 | `test_encoder_layer_3` | ❌ | 0.045 |
| → SelfAttention | `test_attention_layer_3` | ❌ | 0.042 |
| → → Linear Q/K/V | `test_linear_qkv` | ✅ | 1e-6 |
| → → Softmax | `test_softmax_attention` | ❌ | 0.040 |

**定位结论**: 问题集中在 Encoder Layer 3 的 Attention Softmax 计算

#### 3.2 最小复现脚本

**文件**: `issue_repro_examples/issue_XXX_softmax_precision.py`

```python
# 复现特定形状下 Softmax 数值差异
import numpy as np
import torch
import mindspore

# 从原始失败案例提取的输入
input_np = np.load("/tmp/failure_case/layer_3_input.npy")

def test_softmax():
    # PyTorch
    x_pt = torch.tensor(input_np)
    out_pt = torch.nn.functional.softmax(x_pt, dim=-1)
    
    # MindSpore
    x_ms = mindspore.Tensor(input_np)
    out_ms = mindspore.ops.Softmax(axis=-1)(x_ms)
    
    max_diff = np.max(np.abs(out_pt.numpy() - out_ms.asnumpy()))
    return max_diff

if __name__ == "__main__":
    diff = test_softmax()
    print(f"Max diff: {diff:.6e}")  # > 1e-3 则确认问题
```

**复现结果**:
```
形状: (2, 12, 16, 64)  # batch, heads, seq, seq
Max diff: 4.567890e-02  # ❌ 超过阈值 1e-3
结论: 确认 MindSpore Softmax 在特定形状下有精度问题
```

---

### 4. 其他信息

**影响模型**: [列表]

**临时 workaround**:
- 在一致性测试中使用 rtol=1e-2, atol=1e-2
- 或在转换代码中替换为: `mint.softmax(x, dim=-1)` → `mint.exp(x) / mint.sum(mint.exp(x), dim=-1, keepdim=True)`

**MindSpore Issue**: [链接]

**修复版本**: [如 MindSpore 2.3.0]
```

---

**参考**: [MindSpore Bug 发现与诊断指南](docs/MINDSPORE_BUG_DISCOVERY_GUIDE.md)

---

## Issue #002: ALIGN AlignModel image_embeds/logits 数值差异

**状态**: 已修复 ✅ / 非 MindSpore Bug ❌

**组件**: 测试框架 - 权重复制函数 `copy_weights_from_pytorch_to_mindspore()`

---

### 1. 原始用例（失败场景）

**测试文件**: `models/align/test_case/test_pytorch_mindspore_consistency.py::TestAlignModelConsistency`

**运行命令**:
```bash
pytest models/align/test_case/test_pytorch_mindspore_consistency.py::TestAlignModelConsistency -v
```

**失败信息**:
```
Max diff: 0.016181, Mean diff: 0.014723
AssertionError: Tensor values differ (rtol=0.01, atol=0.01): AlignModel logits_per_image
```

---

### 2. 报错信息/差异分析

**权重复制状态**:
- 完整 AlignModel: 1124/1234 参数复制成功 (91%)
- **缺失参数**: 110 个 `squeeze_excite` 层权重

**子组件单独测试**:
| 组件 | 复制率 | 最大差异 | 状态 |
|------|--------|----------|------|
| AlignVisionModel | 91% | 3.35e-12 | ✅ |
| AlignTextModel | 100% | 9.54e-07 | ✅ |

**完整模型各输出**:
| 输出 | 最大差异 | 状态 |
|------|----------|------|
| text_embeds | 7.45e-08 | ✅ |
| **image_embeds** | **3.57e-02** | ❌ |
| **logits** | **1.56e-02** | ❌ |

---

### 3. 拆解细化后的用例

**排查脚本**: `models/align/test_case/debug_alignment.py`

**关键发现**:
- 子组件单独测试**完全通过**
- 完整模型中 **image_embeds** 差异 3.57%
- 基础矩阵操作测试通过

**问题根源**:
- **非 MindSpore Bug**，是权重复制函数的**命名映射不完整**
- PyTorch: `squeeze_excite.expand.weight`
- MindSpore: 命名不同导致无法匹配

**缺失参数示例**:
```
vision_model.encoder.blocks.0.squeeze_excite.expand.weight
vision_model.encoder.blocks.0.squeeze_excite.expand.bias
... (共 110 个)
```

---

### 4. 其他信息

**是否 MindSpore Bug**: ❌ **否**

**根因**: 权重复制函数命名映射不完整
- PyTorch: `squeeze_excite.expand.weight`
- MindSpore: `squeeze_excite.expand_conv.weight`
- 差异: `expand` vs `expand_conv`

**修复详情**:
```python
# 在 copy_weights_from_pytorch_to_mindspore() 中添加关键映射
candidates.append(
    pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.")
)
```

**修复结果**:
- 权重复制率: 91% (1124/1234) -> 100% (86/86)
- AlignModel 一致性测试: ❌ -> ✅ 通过
- 精度: logits 差异 1.6% -> < 1%

**提交**: `70216f4`

**参考**: `models/align/test_case/debug_alignment.py`
