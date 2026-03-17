---
name: pytorch-mindspore-debugging
description: Debug PyTorch vs MindSpore consistency test failures. Use when tests fail with "Tensor values differ" to identify whether the issue is weight copy, conversion error, or MindSpore framework bug.
---

# PyTorch-MindSpore 一致性测试调试指南

当一致性测试失败时，系统性地排查问题根源。

## 调试流程概览

```
测试失败
    ↓
Step 1: 检查权重复制率
    ↓ (< 100%)
Step 2: 修复命名映射 → 重新测试
    ↓ (= 100% 但仍失败)
Step 3: 逐层定位差异层
    ↓
Step 4: 单算子验证
    ↓
判定: 转换错误 vs MindSpore Bug
```

---

## Step 1: 检查权重复制率

**目标**: 确认权重复制是否完整

**操作**:
1. 在 `copy_weights_from_pytorch_to_mindspore()` 中添加 `verbose=True`
2. 运行测试查看输出

```python
copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model, verbose=True)

if len(missing) > 0:
    print(f"Missing {len(missing)} parameters:")
    for m in missing[:10]:
        print(f"  - {m}")
```

**判定**:
- **copied < 100%**: 进入 Step 2 修复命名映射
- **copied = 100%**: 进入 Step 3 逐层定位

---

## Step 2: 修复命名映射

**目标**: 解决 PyTorch 和 MindSpore 参数名不匹配

**常见命名差异模式**:

| PyTorch | MindSpore | 修复映射 |
|---------|-----------|---------|
| `layer.0.weight` | `layer_0_weight` | `.` → `_` |
| `squeeze_excite.expand.weight` | `squeeze_excite.expand_conv.weight` | `expand.` → `expand_conv.` |
| `vision_model.encoder.x` | `vision_encoder_x` | 移除 `_model` |

**调试脚本模板**:

```python
# debug_param_names.py
import torch
import mindspore

def debug_naming(pt_model, ms_model):
    """对比 PyTorch 和 MindSpore 参数名"""
    pt_names = list(pt_model.state_dict().keys())
    ms_names = [p.name for p in ms_model.get_parameters()]
    
    print("PyTorch params (sample):")
    for name in pt_names[:20]:
        match = "✅" if any(name.replace(".", "_") == ms_n for ms_n in ms_names) else "❌"
        print(f"  {match} {name}")
    
    print("\nMindSpore params (sample):")
    for name in ms_names[:20]:
        print(f"  📌 {name}")
    
    # 测试特定命名转换
    test_name = "encoder.blocks.0.squeeze_excite.expand.weight"
    candidates = [
        test_name,
        test_name.replace(".", "_"),
        test_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv."),
        test_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
    ]
    
    print(f"\nNaming tests for '{test_name}':")
    for c in candidates:
        match = "✅" if c in ms_names else "❌"
        print(f"  {match} {c}")
```

**修复原则**:
1. 保留所有原始候选名称
2. 按从最具体到最通用的顺序尝试
3. 添加模型特定的命名映射

```python
name_candidates = [
    pt_name,                                               # 原始
    pt_name.replace(".", "_"),                            # 标准转换
    # 模型特定映射（放在前面优先匹配）
    pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv."),
    pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
]
```

---

## Step 3: 逐层定位差异层

**目标**: 找到具体哪个层/组件导致差异

**方法**: 将模型分解为子组件，逐一测试

```python
# 在 debug_alignment.py 中实现

def test_layer_by_layer():
    """逐层测试定位差异"""
    results = {}
    
    # 1. 测试 Embeddings
    pt_emb = pt_model.embeddings(pt_input)
    ms_emb = ms_model.embeddings(ms_input)
    diff = max_diff(pt_emb, ms_emb)
    results['embeddings'] = diff
    print(f"Embeddings: {diff:.6e} {'✅' if diff < 1e-3 else '❌'}")
    
    # 2. 测试各 Encoder 层
    for i in range(num_layers):
        pt_out = pt_model.encoder.layers[i](pt_emb)
        ms_out = ms_model.encoder.layers[i](ms_emb)
        diff = max_diff(pt_out, ms_out)
        results[f'layer_{i}'] = diff
        print(f"Layer {i}: {diff:.6e} {'✅' if diff < 1e-3 else '❌'}")
        
        # 如果某层失败，提前退出继续细分
        if diff > 1e-3:
            break
    
    return results
```

**判定**:
- **所有子组件通过**: 问题在组件组合逻辑（如矩阵乘法、归一化）
- **某子组件失败**: 继续拆解该组件

---

## Step 4: 单算子验证

**目标**: 确认问题是否属于 MindSpore 框架

**方法**: 提取失败的算子，单独测试

```python
# issue_repro_examples/issue_XXX_<op_name>.py

def test_single_operator():
    """单算子测试"""
    # 构造相同输入
    x_np = np.random.randn(2, 16, 64).astype(np.float32)
    
    # PyTorch
    x_pt = torch.tensor(x_np)
    op_pt = torch.nn.LayerNorm(64)
    out_pt = op_pt(x_pt)
    
    # MindSpore
    x_ms = mindspore.Tensor(x_np)
    op_ms = mindspore.nn.LayerNorm((64,))
    out_ms = op_ms(x_ms)
    
    # 对比
    max_diff = np.max(np.abs(out_pt.numpy() - out_ms.asnumpy()))
    
    if max_diff > 1e-3:
        print(f"❌ 单算子差异 {max_diff:.6e} > 1e-3")
        print("可能是 MindSpore 框架问题，记录到 issue_list.md")
    else:
        print(f"✅ 单算子差异 {max_diff:.6e} < 1e-3")
        print("不是单算子问题，检查组合逻辑")
    
    return max_diff
```

---

## 判定标准

### 转换错误（修复转换代码）

- ❌ 权重复制不完整（< 100%）
- ❌ API 调用方式错误（如参数名、维度顺序）
- ❌ 缺少必要的类型转换

### 测试框架问题（修复测试代码）

- ❌ 输入数据不一致
- ❌ 随机种子设置方式不同
- ❌ 预处理/后处理逻辑差异

### MindSpore Bug（记录到 issue_list.md）

- ✅ 单算子测试验证存在差异
- ✅ 相同输入/权重下输出不一致
- ✅ 排除以上所有其他因素

---

## 实用代码片段

### 快速对比函数

```python
def quick_compare(pt_tensor, ms_tensor, name="output"):
    """快速对比两个 tensor"""
    pt_np = pt_tensor.detach().cpu().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    max_diff = np.max(np.abs(pt_np - ms_np))
    mean_diff = np.mean(np.abs(pt_np - ms_np))
    
    print(f"{name}:")
    print(f"  max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
    print(f"  shape: PT={pt_np.shape}, MS={ms_np.shape}")
    
    # 定位最大差异位置
    if max_diff > 0:
        max_idx = np.unravel_index(np.argmax(np.abs(pt_np - ms_np)), pt_np.shape)
        print(f"  max_diff at: {max_idx}")
        print(f"    PT={pt_np[max_idx]:.8f}, MS={ms_np[max_idx]:.8f}")
    
    return max_diff < 1e-3  # True if pass
```

### 权重复制函数（完整版）

```python
def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model, verbose=False):
    """完整的权重复制函数"""
    pt_state = pt_model.state_dict()
    ms_params = {p.name: p for p in ms_model.get_parameters() if p.name}
    
    copied = 0
    missing = []
    
    for pt_name, pt_tensor in pt_state.items():
        pt_numpy = pt_tensor.detach().cpu().numpy()
        
        # 按优先级尝试多种命名格式
        name_candidates = [
            pt_name,                                               # 原始
            pt_name.replace(".", "_"),                            # 标准转换
            # 模型特定映射（根据实际情况添加）
            pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv."),
            pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
        ]
        
        found = False
        for ms_name in name_candidates:
            if ms_name in ms_params:
                try:
                    ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
                    copied += 1
                    found = True
                    break
                except:
                    continue
        
        if not found:
            missing.append(pt_name)
    
    if verbose:
        print(f"Copied: {copied}/{len(pt_state)}")
        if missing:
            print(f"Missing ({len(missing)}): {missing[:5]}")
    
    return copied, missing
```

---

## 常见模式速查表

| 症状 | 可能原因 | 排查方法 |
|-----|---------|---------|
| copied < 100% | 命名映射不完整 | 打印 PyTorch vs MindSpore 参数名对比 |
| 子组件通过，完整模型失败 | 组合逻辑问题 | 检查矩阵乘法、归一化等交叉操作 |
| 特定形状失败 | 边界处理差异 | 测试不同输入尺寸 |
| 随机性不可控 | 种子设置问题 | 固定种子后多次运行对比 |
| 数值不稳定 (inf/nan) | 精度/初始化问题 | 检查中间层输出分布 |

---

## 参考

- `docs/MINDSPORE_BUG_DISCOVERY_GUIDE.md` - 完整的 Bug 发现指南
- `issue_repro_examples/TEMPLATE_issue_reproduction.py` - 复现脚本模板
- `models/align/test_case/debug_alignment.py` - 实际排查示例
