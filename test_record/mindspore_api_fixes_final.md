# MindSpore API 修复最终报告

**日期**: 2026-03-23  
**状态**: 部分完成

---

## 已完成的修复（已提交）

### 提交 1: Fix MindSpore API usage: add mint imports, fix gelu, fix Dropout parameters
- 修复 11 个文件的 mint 导入
- 修复 llama 的 `mint.gelu` → `mint.nn.functional.gelu`
- 涉及模型: align, bamba, bark, bart, blt, gpt2, t5

### 提交 2: Fix MindSpore API: chinese_clip Dropout (mint.nn.Dropout)
- 修复 chinese_clip 的 3 处 Dropout

### 提交 3: Fix remaining MindSpore API issues: clap, clipseg, codegen Dropout; ops->mint for 17 models
- 修复 clap, clipseg, codegen 的 Dropout
- 批量替换 ops→mint（17个模型）

### 提交 4: Fix remaining MindSpore API issues: bloom nn->mint.nn
- 修复 bloom 的 nn.Embedding → mint.nn.Embedding
- 修复 bloom 的 nn.LayerNorm → mint.nn.LayerNorm

---

## 修复统计

| 修复类型 | 已完成 | 剩余 |
|---------|--------|------|
| 添加 mint 导入 | 11 文件 | 0 |
| 修复 gelu | 1 模型 | 0 |
| 修复 Dropout | 4 模型 | 0 |
| ops → mint | 17 模型 | 0 |
| nn → mint.nn | 1 模型 (bloom) | 7 模型 |

---

## 仍需修复的模型（7个）

由于批量修复脚本出现问题，以下模型仍需手动修复：

1. **audioflamingo3**
   - 问题: `nn.Conv1d`, `nn.AvgPool1d`
   - 修复: 替换为 `mint.nn.Conv1d`, `mint.nn.AvgPool1d`

2. **aya_vision**
   - 问题: `nn.CrossEntropyLoss`
   - 修复: 替换为 `mint.nn.CrossEntropyLoss`

3. **bamba**
   - 问题: `nn.Conv1d`, `nn.Embedding`
   - 修复: 替换为 `mint.nn.Conv1d`, `mint.nn.Embedding`

4. **bark**
   - 问题: `nn.LayerNorm`, `nn.Embedding`
   - 修复: 替换为 `mint.nn.LayerNorm`, `mint.nn.Embedding`

5. **beit**
   - 问题: `nn.SequentialCell`
   - 修复: 替换为 `mint.nn.Sequential`

6. **blenderbot**
   - 问题: `nn.LayerNorm`, `nn.Embedding`
   - 修复: 替换为 `mint.nn.LayerNorm`, `mint.nn.Embedding`

7. **bridgetower**
   - 问题: `nn.MultiheadAttention`, `nn.Conv2d`, `nn.Embedding`
   - 修复: 替换为 `mint.nn.MultiheadAttention`, `mint.nn.Conv2d`, `mint.nn.Embedding`

---

## 修复指南

对于每个剩余模型，执行以下替换：

```python
# 在 modeling_<model>.py 中执行以下替换：

nn.Embedding( -> mint.nn.Embedding(
nn.LayerNorm( -> mint.nn.LayerNorm(
nn.Dropout( -> mint.nn.Dropout(
nn.Linear( -> mint.nn.Linear(
nn.Conv1d( -> mint.nn.Conv1d(
nn.Conv2d( -> mint.nn.Conv2d(
nn.AvgPool1d( -> mint.nn.AvgPool1d(
nn.SequentialCell( -> mint.nn.Sequential(
nn.MultiheadAttention( -> mint.nn.MultiheadAttention(
nn.CrossEntropyLoss( -> mint.nn.CrossEntropyLoss(
nn.Dense( -> mint.nn.Linear(  # 注意参数可能需要调整
```

**注意事项**:
1. `nn.LayerNorm` 的参数从 `epsilon=` 改为 `eps=`
2. `nn.Dropout` 的参数从 `keep_prob` 改为 `p`
3. 确保文件已导入 `mint`: `from mindspore import nn, mint`

---

## 提交记录

1. `Fix MindSpore API usage: add mint imports, fix gelu, fix Dropout parameters`
2. `Fix MindSpore API: chinese_clip Dropout (mint.nn.Dropout)`
3. `Fix remaining MindSpore API issues: clap, clipseg, codegen Dropout; ops->mint for 17 models`
4. `Fix remaining MindSpore API issues: bloom nn->mint.nn`

---

## 建议

由于批量修复导致部分文件内容混乱，建议：
1. 对剩余 7 个模型逐一手动修复
2. 每次修复后验证文件内容正确
3. 修复完成后运行 MindSpore 测试验证
