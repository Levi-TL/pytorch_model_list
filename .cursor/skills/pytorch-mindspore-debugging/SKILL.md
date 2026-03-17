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

## 功能执行异常的调试流程

当测试出现**崩溃、报错、异常输出**（而非数值差异）时的排查方法。

### 异常类型分类

| 异常类型 | 示例 | 排查方向 |
|---------|------|---------|
| **类型错误** | `TypeError: unsupported operand type` | 类型转换/注解 |
| **形状错误** | `ValueError: shape mismatch` | 维度/广播规则 |
| **属性错误** | `AttributeError: 'XXX' has no attribute` | API 名/模块映射 |
| **运行时崩溃** | `Segmentation fault`, `Aborted` | 内存/边界/算子限制 |
| **空值/None** | 输出为 `None` 或全零 | 初始化/路径覆盖 |

---

### 异常调试流程

```
异常发生
    ↓
Step 1: 记录完整错误栈
    ↓
Step 2: 定位最小复现代码
    ↓
Step 3: 对比 PyTorch 执行结果
    ↓
Step 4: 判定问题类型
    ↓
修复: 转换代码 / 测试框架 / 记录 MindSpore Bug
```

---

### Step 1: 记录完整错误信息

**收集信息**:
```python
import traceback

try:
    # 你的测试代码
    ms_output = ms_model(ms_input)
except Exception as e:
    print(f"异常类型: {type(e).__name__}")
    print(f"异常消息: {e}")
    print("\n完整堆栈:")
    traceback.print_exc()
    
    # 记录关键信息
    print(f"\n输入信息:")
    print(f"  shape: {ms_input.shape}")
    print(f"  dtype: {ms_input.dtype}")
    print(f"  device: {getattr(ms_input, 'device', 'N/A')}")
```

**关键信息提取**:
- 异常类型（TypeError/ValueError/RuntimeError）
- 错误发生的文件和行号
- 输入张量的形状、类型
- 相关参数的取值

---

### Step 2: 定位最小复现代码

**目标**: 剥离到最简代码仍能复现问题

```python
# 最小复现模板
def minimal_reproduction():
    """剥离模型结构，定位问题算子"""
    
    # 1. 构造最小输入
    x = mindspore.Tensor(np.random.randn(2, 16, 64).astype(np.float32))
    
    # 2. 测试单个算子
    try:
        # 测试 suspect 算子
        out = mindspore.ops.Softmax(axis=-1)(x)
        print(f"✅ Softmax 通过: {out.shape}")
    except Exception as e:
        print(f"❌ Softmax 失败: {e}")
    
    # 3. 测试层
    try:
        ln = mindspore.nn.LayerNorm((64,))
        out = ln(x)
        print(f"✅ LayerNorm 通过: {out.shape}")
    except Exception as e:
        print(f"❌ LayerNorm 失败: {e}")
```

**二分法定位**:
```python
# 在完整模型中使用二分法
def bisect_debug(model, input_tensor):
    """二分法定位问题层"""
    x = input_tensor
    
    # 逐层前向，找到失败的层
    for i, layer in enumerate(model.layers):
        try:
            x = layer(x)
            print(f"Layer {i}: ✅ {type(layer).__name__}")
        except Exception as e:
            print(f"Layer {i}: ❌ {type(layer).__name__} - {e}")
            return i, x  # 返回失败层和上一层的输出
    
    return -1, x  # 全部通过
```

---

### Step 3: 对比 PyTorch 执行

**控制变量对比**:
```python
def compare_execution():
    """相同输入，对比执行过程"""
    
    # 构造相同输入
    x_np = np.random.randn(2, 16, 64).astype(np.float32)
    
    # PyTorch 执行
    x_pt = torch.tensor(x_np)
    try:
        model_pt = torch.nn.LayerNorm(64)
        out_pt = model_pt(x_pt)
        pt_status = f"✅ 输出 shape: {out_pt.shape}"
    except Exception as e:
        pt_status = f"❌ {type(e).__name__}: {e}"
    
    # MindSpore 执行
    x_ms = mindspore.Tensor(x_np)
    try:
        model_ms = mindspore.nn.LayerNorm((64,))
        out_ms = model_ms(x_ms)
        ms_status = f"✅ 输出 shape: {out_ms.shape}"
    except Exception as e:
        ms_status = f"❌ {type(e).__name__}: {e}"
    
    print(f"PyTorch:   {pt_status}")
    print(f"MindSpore: {ms_status}")
    
    # 判定
    if "✅" in pt_status and "❌" in ms_status:
        print("\n🔴 MindSpore 单算子异常 - 可能是框架 Bug")
    elif "❌" in pt_status and "❌" in ms_status:
        print("\n🟡 两端都异常 - 检查输入或用法")
    elif "✅" in pt_status and "✅" in ms_status:
        print("\n🟢 单算子都通过 - 问题在组合逻辑")
```

---

### Step 4: 判定问题类型

#### 转换代码问题（修复 `mindspore_code/`）

**特征**:
- ❌ API 调用方式错误（如参数名、参数顺序）
- ❌ 类型/形状不匹配，但 PyTorch 能运行
- ❌ 使用了 MindSpore 不支持的 PyTorch 特性

**示例**:
```python
# PyTorch
torch.nn.functional.softmax(x, dim=-1)

# 错误转换
mindspore.ops.Softmax(dim=-1)(x)  # ❌ MindSpore 使用 axis 而非 dim

# 正确转换  
mindspore.ops.Softmax(axis=-1)(x)  # ✅
```

**修复**: 更新 `mindspore_code/` 中的对应文件

---

#### 测试框架问题（修复测试代码）

**特征**:
- ❌ 输入数据类型不一致（如 `float64` vs `float32`）
- ❌ 输入形状不匹配（如 `(2, 16)` vs `(2, 16, 1)`）
- ❌ 缺少必要的预处理/后处理

**示例**:
```python
# 错误：类型不匹配
pt_input = torch.randn(2, 16)  # float32
ms_input = mindspore.Tensor(pt_input.numpy().astype(np.float64))  # ❌ float64

# 正确：保持类型一致
ms_input = mindspore.Tensor(pt_input.numpy())  # ✅ float32
```

**修复**: 更新测试文件中的输入构造逻辑

---

#### MindSpore Bug（记录到 `issue_list.md`）

**特征**:
- ✅ 最小复现代码证明相同输入/操作下 MindSpore 异常
- ✅ PyTorch 能正常执行，MindSpore 崩溃/报错
- ✅ 排除输入、用法、环境问题

**示例**:
```python
# 特定形状导致 MindSpore 崩溃
x = mindspore.Tensor(np.zeros((1, 65536)))  # 大尺寸
try:
    out = mindspore.ops.Softmax(axis=-1)(x)
except Exception as e:
    print(f"MindSpore 异常: {e}")  # 记录此问题
    # PyTorch 相同操作正常
```

**记录**:
```markdown
## Issue #XXX: [算子名] 在 [特定条件] 下异常

**状态**: 确认 ✅

**组件**: `mindspore.ops.[OpName]` / `mindspore.nn.[LayerName]`

**异常**: `[异常类型]: [异常消息]`

**复现条件**:
- 输入形状: [shape]
- 数据类型: [dtype]
- 特定参数: [param=value]

**复现代码**: `issue_repro_examples/issue_XXX_[op]_crash.py`

**PyTorch 对比**: ✅ PyTorch 正常执行

**MindSpore Issue**: [链接]
```

---

## 异常调试速查表

| 异常 | 可能原因 | 排查方法 |
|-----|---------|---------|
| `TypeError: unsupported operand` | 类型不匹配 | 检查 `dtype`, 添加 `.astype(np.float32)` |
| `ValueError: shape mismatch` | 维度不一致 | 打印 `x.shape`, 检查 `reshape`/`transpose` |
| `AttributeError: module has no attribute` | API 名错误 | 查 MindSpore 文档，修正 API 名 |
| `RuntimeError: out of memory` | 内存溢出 | 减 batch_size，或检查内存泄漏 |
| `Segmentation fault` | 底层崩溃 | 尝试不同输入大小，定位边界条件 |
| 输出全 `nan`/`inf` | 数值溢出 | 检查 `dtype`, 使用 `float64` 测试 |
| 输出维度与预期不符 | 广播/维度处理差异 | 对比 PyTorch 逐层输出形状 |
| 执行卡住/超时 | 无限循环/算子阻塞 | 检查 `while` 循环条件，或算子限制 |

---

## 完整调试脚本模板

```python
#!/usr/bin/env python3
"""
功能异常调试脚本模板
用法: 复制后填入你的模型/算子信息
"""

import numpy as np
import torch
import mindspore
import traceback


def debug_step_by_step():
    """逐步调试，定位异常"""
    print("=" * 60)
    print("功能异常调试")
    print("=" * 60)
    
    # 1. 构造输入
    print("\n【1. 输入检查】")
    x_np = np.random.randn(2, 16, 64).astype(np.float32)
    x_pt = torch.tensor(x_np)
    x_ms = mindspore.Tensor(x_np)
    print(f"NumPy: {x_np.shape}, {x_np.dtype}")
    print(f"PyTorch: {x_pt.shape}, {x_pt.dtype}")
    print(f"MindSpore: {x_ms.shape}, {x_ms.dtype}")
    
    # 2. 测试单层
    print("\n【2. 单层测试】")
    try:
        model_pt = torch.nn.LayerNorm(64)
        out_pt = model_pt(x_pt)
        print(f"PyTorch: ✅ shape={out_pt.shape}")
    except Exception as e:
        print(f"PyTorch: ❌ {e}")
        traceback.print_exc()
    
    try:
        model_ms = mindspore.nn.LayerNorm((64,))
        out_ms = model_ms(x_ms)
        print(f"MindSpore: ✅ shape={out_ms.shape}")
    except Exception as e:
        print(f"MindSpore: ❌ {e}")
        traceback.print_exc()
        return  # 终止，需要修复
    
    # 3. 对比输出
    print("\n【3. 数值对比】")
    try:
        diff = np.max(np.abs(out_pt.detach().numpy() - out_ms.asnumpy()))
        print(f"Max diff: {diff:.6e}")
        if diff > 1e-3:
            print("⚠️  差异较大，继续排查")
    except Exception as e:
        print(f"对比失败: {e}")
    
    print("\n【建议】")
    print("- 如果 MindSpore 异常，检查 API 名和参数")
    print("- 如果差异大，检查权重复制和命名映射")
    print("- 如果都通过，继续测试完整模型")


if __name__ == "__main__":
    debug_step_by_step()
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
| `AttributeError` | API 名映射错误 | 查 MindSpore API 文档 |
| `TypeError` | 类型不匹配 | 检查 `dtype`, 使用 `float32` |
| `ValueError: shape` | 维度处理差异 | 对比 PyTorch 输出形状 |
| 运行时崩溃 | 算子限制/内存 | 尝试小输入，检查资源使用 |

---

## 参考

- `docs/MINDSPORE_BUG_DISCOVERY_GUIDE.md` - 完整的 Bug 发现指南
- `issue_repro_examples/TEMPLATE_issue_reproduction.py` - 复现脚本模板
- `models/align/test_case/debug_alignment.py` - 数值差异排查示例
- MindSpore API 文档: https://www.mindspore.cn/docs
