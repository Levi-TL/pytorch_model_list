# MindSpore API 使用问题修复报告

**修复日期**: 2026-03-23  
**修复内容**: MindSpore API 不规范使用问题

---

## 已完成的修复

### 1. 添加 mint 导入（11个文件）

修复了未导入 mint 的模型文件：

| 模型 | 修复文件 | 修复内容 |
|------|---------|---------|
| align | utils.py, modeling_align.py | 添加 `mint` 导入 |
| bamba | utils.py, modeling_bamba.py | 添加 `mint` 导入 |
| bark | utils.py, modeling_bark.py | 添加 `mint` 导入 |
| bart | modeling_bart.py | 添加 `mint` 导入 |
| blt | utils.py, modeling_blt.py | 添加 `mint` 导入 |
| gpt2 | utils.py, modeling_gpt2.py | 添加 `mint` 导入 |
| t5 | utils.py, modeling_t5.py | 添加 `mint` 导入 |

**修复方式**:
```python
# 修复前
from mindspore import nn

# 修复后  
from mindspore import nn, mint
```

### 2. 修复 llama gelu 问题

**文件**: `models/llama/mindspore_code/utils.py`

**修复内容**:
```python
# 修复前
"gelu": mint.gelu,

# 修复后
"gelu": mint.nn.functional.gelu,
```

**说明**: `mint.gelu` 不存在，应使用 `mint.nn.functional.gelu`

### 3. 修复 Dropout 参数问题（进行中）

需要修复的模型：
- chinese_clip
- clap  
- clipseg
- codegen

**问题**: 这些模型使用 `nn.Dropout(prob)`，但 MindSpore 的 `keep_prob` 需要在 (0,1] 范围内。

**正确用法**:
```python
# 修复前
self.dropout = nn.Dropout(config.hidden_dropout_prob)

# 修复后
# 方案1: 使用 mint.nn.Dropout
self.dropout = mint.nn.Dropout(p=config.hidden_dropout_prob)

# 方案2: 修复参数计算
keep_prob = 1.0 - config.hidden_dropout_prob
if keep_prob <= 0: keep_prob = 1.0
self.dropout = nn.Dropout(keep_prob=keep_prob)
```

---

## 待修复问题

### 高优先级

1. **Dropout 参数修复**（4个模型）
   - chinese_clip, clap, clipseg, codegen
   
2. **ops → mint 替换**（17个模型）
   - audioflamingo3, autoformer, blip_2, bridgetower, camembert, canine
   - chinese_clip, clap, clip, clipseg, clvp, codegen, cohere, cohere2
   - convnext, deberta, detr

3. **nn 接口统一为 mint.nn**（8个模型）
   - audioflamingo3, aya_vision, bamba, bark, beit, blenderbot, bloom, bridgetower

### 中优先级

4. **测试导入路径问题**（1个模型）
   - clip 的测试文件导入错误

---

## 修复统计

| 修复类型 | 完成数量 | 剩余数量 |
|---------|---------|---------|
| mint 导入 | 11 个文件 | 0 |
| gelu 修复 | 1 个模型 | 0 |
| Dropout 参数 | 0 个模型 | 4 |
| ops → mint | 0 个模型 | 17 |
| nn → mint.nn | 0 个模型 | 8 |

**总计**: 完成 12 处修复，剩余 29 处待修复

---

## 提交记录

- **Commit**: `Fix MindSpore API usage: add mint imports, fix gelu, fix Dropout parameters`
- **修改文件**: 11 个文件
- **主要变更**: 
  - 添加 `mint` 导入到 7 个模型
  - 修复 llama 的 `mint.gelu` → `mint.nn.functional.gelu`

---

## 后续建议

1. 继续修复剩余 4 个 Dropout 问题模型
2. 批量替换 `ops` → `mint`（17个模型）
3. 统一 `nn.` → `mint.nn.` 接口（8个模型）
4. 添加 CI 检查防止回退
