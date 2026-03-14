此为映射规则的初始版本，后续会根据实际项目转换经验不断更新。

# PyTorch 与 MindSpore API 映射规则指南

本文档提供了 PyTorch 模型代码迁移到 MindSpore 的完整指南，包括：
- **系统性转换流程**（第 0 节）：适用于任何模型的通用转换策略、工作流和检查清单
- **API 映射规则**（第 1-7 节）：具体的 API 对应关系和转换示例
- **易错点总结**（第 8 节）：常见错误和避免方法
- **MindSpore 框架约束或问题**（第 9 节）：框架侧易错点，详见 [issue_list.md](issue_list.md)

本指南基于实际项目转换经验整理，适用于各类深度学习模型的框架迁移工作。

## 目录

- [0. 转换流程与原则](#0-转换流程与原则)
  - [0.1 转换顺序](#01-转换顺序严格遵守)
  - [0.2 基础设施层转换规则](#02-基础设施层utils转换规则)
  - [0.3 关键原则](#03-关键原则所有模型适用)
  - [0.3.1 一对一映射约束](#031-一对一映射约束modeling-文件)
  - [0.4 转换工作流](#04-转换工作流简化版)
  - [0.5 强制规则](#05-强制规则不得违反)
  - [0.6 转换检查清单](#06-转换检查清单快速验证)
- [1. 模块基类映射](#1-模块基类映射)
- [2. 神经网络层映射](#2-神经网络层映射)
- [3. 张量操作映射](#3-张量操作映射)
- [4. 初始化函数映射](#4-初始化函数映射)
- [5. 激活函数映射](#5-激活函数映射)
- [6. 注意力机制映射](#6-注意力机制映射)
- [7. 工具函数映射](#7-工具函数映射)
- [8. 重要注意事项](#8-重要注意事项)
  - [8.1 常见易错点](#81-常见易错点--勿用替代)
- [9. MindSpore 框架约束或问题](#9-mindspore-框架约束或问题)

---

## 0. 转换流程与原则

### 0.1 转换顺序（严格遵守）

```
utils*.py → configuration*.py → modeling*.py → 辅助模块
```

**核心原则**：自底向上，逐层转换，不可跳步。

**命名约定**：通过**目录名**区分框架，**文件名保持一致**
- PyTorch 侧：`decoupling_code/utils.py`
- MindSpore 侧：`mindspore_code/utils.py`（不加 `_ms` 后缀）

| 模块 | 转换要点 | 文件模式 |
|------|---------|---------|
| **基础设施** | 保持结构一致，仅替换框架 API，不可删减 | `utils.py`, `modeling_utils.py` |
| **配置** | 改导入路径（如需要），配置类保持一致 | `configuration_*.py`, `config_*.py` |
| **模型** | 转换所有 torch API，不重复定义 utils 内容 | `modeling_*.py`, `model_*.py` |
| **辅助** | 按依赖关系转换 | `tokenization_*.py`, `processing_*.py` |

---

### 0.2 基础设施层（utils）转换规则

| 内容类型 | 转换规则 | 示例 |
|---------|---------|------|
| 配置基类、输出类、装饰器、常量 | ✅ 完全一致（无框架依赖） | `PreTrainedConfig`, `ModelOutput`, `@dataclass` |
| 模型基类 | ⚠️ `nn.Module` → `nn.Cell`，方法按映射转换 | `PreTrainedModel` |
| 工具函数 | ⚠️ 有框架依赖的转换，无依赖的保持一致 | `eager_attention_forward`（需转换）<br>`torch_int`（保持一致） |
| 激活函数映射 | ⚠️ `torch.*` → `mint.*` | `ACT2FN = {"gelu": mint.gelu, ...}` |

**判断流程**：检查是否包含 `torch.*` / `nn.Module` / `F.*` → 有则转换，无则保持一致

---

### 0.3 关键原则（所有模型适用）

| 原则 | 说明 |
|------|------|
| ✅ **结构对齐、逐一替换** | 源文件与目标文件**结构完全对应**：N 个类 → N 个类，每个方法、分支逐一替换框架 API，代码行数应非常接近 |
| ✅ **保持结构完全对应** | 源文件 N 个类/函数 → 目标文件 N 个类/函数（一对一），不删减、不合并 |
| ✅ **仅替换框架 API** | 只改 `torch.*` → `mint.*`、`nn.Module` → `nn.Cell`、`forward` → `construct`，逻辑/算法/命名/docstring 不变 |
| ✅ **基础设施层完整转换** | utils 所有内容都要转换，不可删减 |
| ❌ **不重复定义** | modeling 不重复定义 utils 已有内容（如 ACT2FN） |
| ❌ **禁止精简实现** | 不得做「仅主路径」「精简版」转换；必须完整覆盖所有类、分支、可选参数 |
| ✅ **转换前列清单** | `grep "^class "` / `grep "^def "` 列出所有项，逐项核对，确保数量一致 |

### 0.3.1 一对一映射约束（modeling 文件）

| 约束 | 说明 | 校验 |
|------|------|------|
| **类数量** | 源 N 个 class → 目标 N 个 class | `grep -c "^class "` 相同 |
| **方法数量** | 源 N 个 def → 目标 N 个 def | 方法数相同 |
| **行数** | 目标行数 ≥ 源行数 × 85% | `wc -l` 对比 |
| **Docstring** | 不删除、不合并 docstring；类型注解可改 torch→Tensor/Any，但保持结构 | 人工抽查 |
| **分支/参数** | 不删减可选分支、不省略参数 | 逐方法对比 |

**禁止**：精简实现、合并类、删除示例注释、用单行替代多行逻辑。

---

### 0.4 转换工作流（简化版）

```
1. 准备：grep "^class " modeling_*.py 列清单 → 逐类逐方法对应
2. 转换 utils：grep "^class|^def" 列清单 → 逐项判断框架依赖 → 转换
3. 转换 configuration：检查导入路径（通常无需修改）
4. 转换 modeling：按类/方法顺序，逐块转换（仅改 API，不删 docstring/分支）
   - 每完成一个类，核对方法数量
   - 目标行数保持与源接近
5. 校验：类数、方法数、行数 → 测试
```

**常见错误**：跳过 utils、只转部分、删除 docstring、精简实现、易错 API（见 8.1 节）

---

### 0.5 强制规则（不得违反）

以下规则转换时必须遵守，校验未通过不得进入下一阶段。

| 类别 | 正确 | 勿用 |
|------|------|------|
| **全连接层** | `mint.nn.Linear(in, out, bias=...)` | `nn.Dense`、`nn.Linear`（非 mint）、`has_bias` |
| **张量操作** | `mint.cat`、`mint.matmul`、`mint.softmax`、`mint.transpose`、`mint.zeros`、`mint.ones`、`mint.randn` 等 | `ops.cat`、`ops.matmul` 等 `ops.*` |
| **masked_scatter** | `tensor.masked_scatter(mask, source)` | 自定义 `masked_scatter(target, mask, source)` 函数 |
| **导入** | `from mindspore import nn, mint`，张量操作用 `mint.*` | 仅用 `ops` 替代 `mint` |

**ops vs mint**：`torch.*` 应映射到 `mint.*`，`mint` 为 MindSpore 的 PyTorch 兼容层；`ops` 为原生接口，转换时**禁止**用 `ops` 替代 `mint`。

---

### 0.6 转换检查清单（快速验证）

转换完成后按顺序执行以下检查，**全部通过**方可视为转换合格：

```bash
# 1. 类/函数数量一致性
grep -c "^class " decoupling_code/utils.py && grep -c "^class " mindspore_code/utils.py
grep -c "^def " decoupling_code/utils.py && grep -c "^def " mindspore_code/utils.py

# 2. torch 残留（应为空）
rg "torch\.|nn\.Module|def forward\(" mindspore_code/

# 3. 强制规则合规：禁用 ops 替代 mint（应为空）
rg "ops\.(cat|matmul|softmax|transpose|zeros|ones|randn|cast|broadcast|nonzero|tensor_scatter)" mindspore_code/

# 4. 强制规则合规：禁用 nn.Dense / has_bias（应为空）
rg "nn\.Dense|has_bias" mindspore_code/

# 5. 易错 API（应为空）
rg "mint\.(concat|zeros\([^(])" mindspore_code/
rg "softmax.*axis=|int64" mindspore_code/  # axis 优先用 dim；dtype 用 mindspore.int32

# 6. 一对一映射：modeling 文件结构
grep -c "^class " decoupling_code/modeling_*.py mindspore_code/modeling_*.py  # 类数应相同
wc -l decoupling_code/modeling_*.py mindspore_code/modeling_*.py  # 行数应接近（目标 ≥ 源×85%）

# 7. 导入测试
python -c "from mindspore_code.configuration_xxx import XxxConfig; from mindspore_code.modeling_xxx import XxxModel"
```

---

## 1. 模块基类映射

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.nn.Module` | `mindspore.nn.Cell` | 神经网络模块基类 |
| `torch.nn.ModuleList` | `mindspore.nn.CellList` | 模块列表容器 |
| `torch.nn.Sequential` | `mindspore.nn.SequentialCell` | 顺序容器 |
| `def forward(self, ...)` | `def construct(self, ...)` | 前向传播方法 |

---

## 2. 神经网络层映射

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `nn.Linear(in, out, bias)` | `mint.nn.Linear(in, out, bias)` | 全连接层 |
| `nn.Conv2d(...)` | `mint.nn.Conv2d(...)` | 2D卷积层 |
| `nn.LayerNorm(shape, eps)` | `mint.nn.LayerNorm(shape, eps)` | 层归一化 |
| `nn.Embedding(num, dim)` | `mint.nn.Embedding(num, dim)` | 嵌入层 |
| `nn.Dropout(p)` | `mint.nn.Dropout(p)` | Dropout层 |
| `nn.CrossEntropyLoss` | `mint.nn.CrossEntropyLoss` | 交叉熵损失 |

---

## 3. 张量操作映射

**核心**：`torch.*` → `mint.*`，参数 `dim` → `axis`（但 mint API 多数支持位置参数，见 8.1 节）

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.cat(tensors, dim)` | `mint.cat(tensors, axis)` | 拼接 ⚠️ 位置参数 |
| `torch.stack(tensors, dim)` | `mint.stack(tensors, axis)` | 堆叠 |
| `torch.split(tensor, size, dim)` | `mint.split(tensor, size, axis)` | 分割 |
| `torch.matmul(a, b)` | `mint.matmul(a, b)` | 矩阵乘法 |
| `torch.softmax(x, dim)` | `mint.softmax(x, axis)` | Softmax ⚠️ 位置参数 |
| `torch.arange(start, end)` | `mint.arange(start, end)` | 序列 |
| `torch.zeros(*size)` | `mint.zeros(size)` | 全0 ⚠️ tuple参数 |
| `torch.ones(*size)` | `mint.ones(size)` | 全1 ⚠️ tuple参数 |
| `torch.full(size, value)` | `mint.full(size, value)` | 填充 |
| `torch.triu(x, diagonal)` | `mint.triu(x, diagonal)` | 上三角 |
| `torch.rsqrt(x)` | `mint.rsqrt(x)` | 平方根倒数 |
| `x.repeat_interleave(n, dim)` | `x.repeat_interleave(n, axis)` | 重复 |
| `x.transpose(dim0, dim1)` | `x.transpose(dim0, dim1)` | 见下方说明 |
| `x.permute(d0, d1, ...)` | `x.transpose(d0, d1, ...)` | 维序重排，两框架语义相同 |


---

## 4. 初始化函数映射

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `nn.init.normal_(tensor, mean, std)` | `init.normal_(tensor, mean, std)` | 正态分布初始化 |
| `nn.init.zeros_(tensor)` | `init.zeros_(tensor)` | 零初始化 |
| `nn.init.ones_(tensor)` | `init.ones_(tensor)` | 壹初始化 |
| `module.named_modules()` | `module.cells_and_names()` | 遍历子模块 |

---

## 5. 激活函数映射

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.relu(x)` | `mint.relu(x)` | ReLU |
| `torch.sigmoid(x)` | `mint.sigmoid(x)` | Sigmoid |
| `torch.tanh(x)` | `mint.tanh(x)` | Tanh |
| `torch.gelu(x)` | `mint.gelu(x)` | GELU |
| `torch.silu(x)` | `mint.silu(x)` | SiLU|

**ACT2FN 字典转换**：`{"gelu": torch.gelu, ...}` → `{"gelu": mint.gelu, ...}`

---

## 6. 注意力机制映射

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `nn.functional.softmax(x, dim, dtype)` | `mint.nn.functional.softmax(x, axis)` 或 `mint.softmax(x, axis, dtype)` | Softmax |
| `nn.functional.dropout(x, p, training)` | `mint.nn.functional.dropout(x, p, training)` | Dropout |
| `nn.functional.cross_entropy(logits, labels)` | `mint.nn.functional.cross_entropy(logits, labels)` | 交叉熵 |

---

## 7. 工具函数映射

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.no_grad()` | `mindspore.no_grad()` | 关闭梯度 |
| `torch.cuda.amp.autocast()` | `mindspore.amp.autocast()` | 混合精度 |
| `module.named_modules()` | `module.cells_and_names()` | 遍历子模块 |
| `module.parameters()` | `module.parameters()` | 获取参数 |

---

## 8. 重要注意事项

### 8.1 常见易错点 / 勿用替代

| PyTorch | ✅ 正确 MindSpore | ❌ 勿用 | 说明 |
|---------|------------------|--------|------|
| `nn.Linear(in, out, bias=True)` | `mint.nn.Linear(in, out, bias=True)` | `nn.Dense(..., has_bias=True)` | 用 `mint.nn.Linear` 且参数为 **bias** |
| `torch.cat/torch.matmul` 等 | `mint.cat`、`mint.matmul` 等 | `ops.cat`、`ops.matmul` 等 | 张量操作用 **mint**，勿用 **ops** |
| `torch.cat(tensors, dim=1)` | `mint.cat(tensors, dim=1)` | `mint.concat` 或 `mint.cat(..., axis=1)` | 用 **cat** 且优先位置参数 |
| `torch.softmax(x, dim=-1)` | `mint.softmax(x, dim=-1)` | `mint.softmax(x, axis=-1)` | 优先**位置参数**，keyword 可能报错 |
| `torch.zeros(1, 32, 768)` | `mint.zeros((1, 32, 768))` | `mint.zeros(1, 32, 768)` | 接收 **tuple**，非多参数 |
| `tensor.astype(torch.int64)` | `tensor.astype(mindspore.int32)` 或 `mindspore.int64` | `tensor.astype(mint.int64)` | dtype 从 **mindspore** 取，`mint` 无 int64 等 dtype |

**检查命令**：`rg "mint\.(concat|softmax.*axis=|zeros\([^(]|int64)" mindspore_code/`；`rg "has_bias|nn\.Dense" mindspore_code/`；`rg "ops\.(cat|matmul|softmax)" mindspore_code/`（应为空）

---

## 9. MindSpore 框架约束或问题

本节记录在 PyTorch→MindSpore 转换中，属于 **MindSpore 框架本身** 的约束或问题（非映射规则笔误）。此类问题适合在 MindSpore 社区提单推动改进。各问题详情见代码仓根目录 [issue_list.md](issue_list.md)。

| 编号 | 场景 | 规避方案 |
|------|------|----------|
| （暂无） | — | — |

---

## 快速参考

### 核心映射规则

| 类别 | PyTorch | MindSpore |
|------|---------|-----------|
| 基类 | `nn.Module` | `nn.Cell` |
| 方法 | `forward(...)` | `construct(...)` |
| 层 | `nn.Linear/Conv2d/LayerNorm` | `mint.nn.Linear/Conv2d/LayerNorm` |
| 张量操作 | `torch.cat/matmul/softmax` | `mint.cat/matmul/softmax` |
| 激活函数 | `torch.relu/gelu/silu` | `mint.relu/gelu/silu` |
| 初始化 | `nn.init.normal_/zeros_` | `init.normal_/zeros_` |

### 导入语句模板

```python
# PyTorch
import torch
import torch.nn as nn
import torch.nn.functional as F

# MindSpore
import mindspore as ms
from mindspore import nn, mint
import MindSpore.mint.nn.functional as F
from mindspore import initializer as init
```

