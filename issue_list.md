# MindSpore 框架约束或问题清单

本文档记录 PyTorch→MindSpore 迁移过程中发现的、属于 **MindSpore 框架本身** 的约束或潜在问题。

分类：
- **确认**: 已通过最小复现验证，确属 MindSpore 问题
- **待验证**: 需要进一步验证是否属于框架问题
- **已修复**: MindSpore 新版本已修复

---

## Issue #001: 示例 - MindSpore LayerNorm 数值精度差异

**状态**: 待验证 ⏳

**组件**: `mindspore.nn.LayerNorm`

**现象**: 
相同输入和权重下，MindSpore LayerNorm 输出与 PyTorch 差异约 1e-2，超过 rtol=1e-3 容差。

**复现文件**: `issue_repro_examples/issue_001_layernorm_precision.py`

**对比数据**:
- PyTorch 输出: mean=-0.001234, std=0.998765
- MindSpore 输出: mean=0.002345, std=1.001234
- 最大差异: 0.018765

**影响模型**: bert, bart, albert 等使用 LayerNorm 的模型

**临时 workaround**: 
在一致性测试中使用放宽的容差 rtol=1e-2

**MindSpore Issue**: [链接待添加]

---

## 使用模板

发现新问题时，复制以下模板添加：

```markdown
## Issue #XXX: [标题]

**状态**: 待验证 ⏳ / 确认 ✅ / 已修复 ✅

**组件**: `mindspore.xxx.xxx`

**现象**:
[详细描述]

**复现文件**: `issue_repro_examples/issue_XXX_xxx.py`

**对比数据**:
- PyTorch 输出: [值]
- MindSpore 输出: [值]
- 最大差异: [数值]

**影响模型**: [列表]

**临时 workaround**:
[描述如何规避]

**MindSpore Issue**: [链接]

**修复版本**: [如 MindSpore 2.3.0]
```

---

**参考**: [MindSpore Bug 发现与诊断指南](docs/MINDSPORE_BUG_DISCOVERY_GUIDE.md)
