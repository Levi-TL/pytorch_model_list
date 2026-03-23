---
name: ms-model-conversion
description: Converts PyTorch model code to MindSpore mint APIs. Focused on the conversion step from decoupled PyTorch code to MindSpore mindspore_code. Use after decoupling is complete and before test generation.
---

> ⚠️ **强制执行规则（必读）**
> 
> 本 skill **必须由当前 LLM 直接执行所有转换操作**，**严禁**使用 sub agent/task 工具代理执行。
> 
> 原因：转换过程需要在每个步骤后立即执行校验命令，sub agent 会跳过这些检查，导致质量失控。
> 
> ❌ 错误做法：调用 Task/subagent 工具让其他 agent 执行转换  
> ✅ 正确做法：当前 LLM 亲自读取源文件 → 修改 → 写入 → 执行校验命令

---

# MindSpore 模型代码转换（转换步骤专用）

本 skill 专注于将解耦后的 PyTorch 代码转换为 MindSpore 的 `mindspore_code/`。这是 5 步转换流程中的第 3 步。

**前置条件**：`models/<model>/decoupling_code/` 已完成且 PyTorch 测试通过  
**输出目标**：`models/<model>/mindspore_code/`

---

## 执行前必读

必须阅读以下文档的对应章节：
- `PyTorch_MindSpore_API_MAPPING.md` 第 0.3.1 节（一对一映射约束）
- `PyTorch_MindSpore_API_MAPPING.md` 第 0.5 节（强制规则）
- `PyTorch_MindSpore_API_MAPPING.md` 第 0.6 节（转换检查清单）
- `PyTorch_MindSpore_API_MAPPING.md` 第 2–3 节（层与张量映射）
- `PyTorch_MindSpore_API_MAPPING.md` 第 8.1 节（易错点）

**要求**：按表逐项转换，**不得删减 docstring 或精简实现**。

---

## 处理顺序

按以下顺序逐个文件转换：
1. **utils** → `utils.py`
2. **configuration** → `configuration_<model>.py`
3. **modeling** → `modeling_<model>.py`
4. **auxiliary** → 其他辅助文件

---

## 核心转换规则

### 1. torch 必须彻底清零

三处均需处理，否则视为转换未完成：

| 范围 | 要求 | 示例 |
|------|------|------|
| **可执行代码** | 所有 `torch.xxx`、`@torch.no_grad`、`torch.inference_mode` 等一律改为 `mint.xxx` 或移除；不得出现 `import torch` / `from torch` | `torch.ones_like(x)` → `mint.ones(x.shape, dtype=x.dtype)`；`torch.tensor(..., device=)` → `mint.tensor(..., dtype=)` 并去掉 device |
| **类型注解** | 参数/返回值中的 `torch.Tensor`、`torch.LongTensor` 等改为 `Tensor` 或 `mindspore.Tensor`（可从 mindspore 导入） | `def f(x: torch.FloatTensor)` → `def f(x: Tensor)` |
| **Docstring / 示例** | docstring 与示例代码中的 `torch.FloatTensor`、`torch.LongTensor`、`>>> import torch`、`>>> torch.xxx` 等改为「Tensor」或 MindSpore 等价描述/示例，避免残留 torch 字样导致误判 | 可统一写为「`Tensor` of shape (...)」；示例改为 MindSpore 或删除/标注为 PyTorch 示例 |

### 2. 方法名强制修改

所有 `def forward(` 必须改为 `def construct(`，**不允许** `mindspore_code` 中出现 `def forward(`。

### 3. 基础映射

| PyTorch | MindSpore |
|---------|-----------|
| `nn.Module` | `nn.Cell` |
| `forward` | `construct` |
| `torch.` | `mint.` |
| `device=` | 移除 |
| `requires_grad=` | 移除 |
| `torch.jit.is_tracing()` | 移除 |

---

## 强制映射规则（不得违反）

| 类别 | 正确 | 勿用 |
|------|------|------|
| 全连接层 | `mint.nn.Linear(in, out, bias=...)` | `nn.Dense`、`has_bias` |
| 张量操作 | `mint.cat/matmul/softmax/transpose/zeros/ones/randn` | `ops.cat`、`ops.matmul` 等 |
| masked_scatter | `tensor.masked_scatter(mask, source)` | 自定义 `masked_scatter` 函数 |
| 导入 | `from mindspore import nn, mint` | 仅用 `ops` 替代 `mint` |

---

## ⚠️ 关键：nn 层必须统一使用 mint.nn（不得混用）

以下层**必须**使用 `mint.nn`，禁止直接使用 `nn`：

| PyTorch 层 | 正确用法（必须） | 错误用法（禁止） | 参数差异说明 |
|------------|-----------------|-----------------|-------------|
| `nn.Embedding` | `mint.nn.Embedding(num, dim)` | `nn.Embedding` | 相同 |
| `nn.Linear` | `mint.nn.Linear(in, out, bias=True)` | `nn.Dense`、`nn.Linear` | 使用 `bias` 而非 `has_bias` |
| `nn.LayerNorm` | `mint.nn.LayerNorm((shape,), eps=1e-5)` | `nn.LayerNorm` | 使用 `eps` 而非 `epsilon` |
| `nn.Dropout` | `mint.nn.Dropout(p=0.1)` | `nn.Dropout(keep_prob=0.9)` | 使用 `p`（丢弃概率），而非 `keep_prob` |
| `nn.Conv1d` | `mint.nn.Conv1d(in, out, kernel, ...)` | `nn.Conv1d` | MindSpore 为 4D 输入，需注意 reshape |
| `nn.Conv2d` | `mint.nn.Conv2d(in, out, kernel, ...)` | `nn.Conv2d` | 相同 |
| `nn.AvgPool1d` | `mint.nn.AvgPool1d(kernel, stride)` | `nn.AvgPool1d` | 相同 |
| `nn.MultiheadAttention` | `mint.nn.MultiheadAttention(embed_dim, num_heads)` | `nn.MultiheadAttention` | 相同 |
| `nn.Sequential` | `mint.nn.Sequential(*layers)` | `nn.SequentialCell` | 使用 `Sequential` 而非 `SequentialCell` |
| `nn.CrossEntropyLoss` | `mint.nn.CrossEntropyLoss()` | `nn.CrossEntropyLoss` | 相同 |
| `nn.Softmax` | `mint.nn.Softmax(dim=-1)` 或 `mint.nn.functional.softmax` | `nn.Softmax` | 相同 |

---

## 激活函数必须使用 mint.nn.functional（严禁直接使用 mint.xx）

PyTorch 中 `torch.nn.functional.xx`（通常别名为 `F.xx`）必须映射到 MindSpore 的 `mindspore.mint.nn.functional.xx`：

```python
# PyTorch 风格
import torch.nn.functional as F
x = F.gelu(x)
x = F.relu(x)
x = F.softmax(x, dim=-1)

# ✅ 正确的 MindSpore 映射
import mindspore.mint.nn.functional as F
x = F.gelu(x)
x = F.relu(x)
x = F.softmax(x, dim=-1)

# 或者使用完整路径
x = mint.nn.functional.gelu(x)
```

**严禁以下错误用法**（这些接口不存在）：
- ❌ `mint.gelu(x)` - 不存在
- ❌ `mint.relu(x)` - 不存在
- ❌ `mint.silu(x)` - 不存在
- ❌ `mint.softmax(x)` - 不存在
- ❌ `ops.gelu(x)` - 不符合规范

**激活函数映射表**：

| PyTorch (F.xx) | 正确用法（必须） | 错误用法（禁止） |
|---------------|-----------------|-----------------|
| `F.gelu` | `mint.nn.functional.gelu` | `mint.gelu` |
| `F.relu` | `mint.nn.functional.relu` | `mint.relu` |
| `F.silu` / `F.swish` | `mint.nn.functional.silu` | `mint.silu` |
| `F.softmax` | `mint.nn.functional.softmax` | `mint.softmax` |
| `F.tanh` | `mint.nn.functional.tanh` | `mint.tanh` |
| `F.sigmoid` | `mint.nn.functional.sigmoid` | `mint.sigmoid` |
| `F.dropout` | `mint.nn.functional.dropout` | - |

---

## 导入规范

**必须导入 mint**：
```python
# ✅ 正确
from mindspore import nn, mint

# ❌ 错误（会导致使用 nn.Embedding 等非 mint 接口）
from mindspore import nn
```

---

## 一对一映射原则

必须遵守：
- 源文件 N 个类 → 目标文件 N 个类；N 个方法 → N 个方法
- 不删除、不合并类或方法；docstring 结构保留，仅将其中 torch 相关表述改为 Tensor/MindSpore
- 目标文件行数应与源文件接近（通常相差 < 15%），结构逐块对应

---

## 易错点提醒

| 易错点 | 正确 | 错误 |
|--------|------|------|
| `mint.cat` | `mint.cat`（勿用 concat） | `mint.concat` |
| `mint.zeros` | `mint.zeros((...))` 需 tuple | `mint.zeros(...)` |
| dtype | `mindspore.int32` | `mint.int64` |

---

## 规则源

- 详细映射：`PyTorch_MindSpore_API_MAPPING.md`
- 速查参考：`.cursor/skills/pytorch-mindspore-conversion/reference.md`

---

## 转换完成校验（必须全部通过）

**执行以下 7 项检查，必须全部为空方可完成转换**：

```bash
# 1. mint 导入检查（应为空）
grep -r "from mindspore import nn$" models/<model>/mindspore_code/

# 2. nn 层混用检查（应为空）
grep -E "\bnn\.(Embedding|LayerNorm|Dropout|Linear|Conv1d|Conv2d|AvgPool1d|MultiheadAttention|SequentialCell|CrossEntropyLoss)\(" models/<model>/mindspore_code/ | grep -v "mint\.nn"

# 3. Dropout 参数检查（应为空）
grep -E "mint\.nn\.Dropout\([^)]*keep_prob" models/<model>/mindspore_code/

# 4. 激活函数检查（应为空）- 检查是否错误使用 mint.gelu/mint.relu 等（必须用 mint.nn.functional）
grep -E "\bmint\.(gelu|relu|silu|swish|tanh|sigmoid|softmax|dropout)\(" models/<model>/mindspore_code/

# 5. ops 混用检查（应为空）
grep -E "\bops\.(matmul|transpose|cat|zeros|ones|softmax|gelu|relu)" models/<model>/mindspore_code/

# 6. torch 残留检查（应为空）
rg "torch\.|import torch|from torch" models/<model>/mindspore_code/

# 7. forward 残留检查（应为空）
rg "def forward\(" models/<model>/mindspore_code/
```

以上 7 项检查**必须全部为空**方可认为转换完成。若任一项有输出，必须返回修复。

---

## 自检清单（转换完成前必须全部勾选）

- [ ] **mint 导入检查**：所有 `from mindspore import nn` 已改为 `from mindspore import nn, mint`
- [ ] **层接口统一检查**：没有直接使用 `nn.Embedding`、`nn.LayerNorm`、`nn.Dropout`、`nn.Linear`（必须用 `mint.nn`）
- [ ] **Dropout 参数检查**：所有 `mint.nn.Dropout` 使用 `p=` 参数（如 `p=config.dropout`），而非 `keep_prob=`
- [ ] **LayerNorm 参数检查**：`mint.nn.LayerNorm` 使用 `eps=` 参数，而非 `epsilon=`
- [ ] **激活函数检查**：使用 `mint.nn.functional.xx`（如 `F.gelu`、`F.relu`），而非 `mint.gelu`、`mint.relu`（这些接口不存在）
- [ ] **张量操作检查**：使用 `mint.matmul/transpose/cat/zeros/ones`，而非 `ops.xxx`
- [ ] **torch 清零检查**：`rg "torch\.|import torch|from torch" mindspore_code/` 无匹配
- [ ] **forward 改名检查**：`rg "def forward\(" mindspore_code/` 无匹配
- [ ] **一对一映射检查**：类数相同，行数相差 < 15%
- [ ] **校验命令全通过**：上述 7 项 grep 检查全部为空

---

## 输出结构

转换完成后应产生以下结构：

```
models/<model>/
├── decoupling_code/     # 输入（保持不变）
└── mindspore_code/      # 输出（本次转换产出）
    ├── __init__.py
    ├── utils.py
    ├── configuration_<model>.py
    └── modeling_<model>.py
```

---

## 与完整流程的关系

本 skill 是 5 步转换流程中的**第 3 步**：

1. **解耦** → 使用 `pytorch-mindspore-conversion` skill 步骤 1
2. **PyTorch 测试** → 使用 `pytorch-mindspore-conversion` skill 步骤 2
3. **转换（本 skill）** → `ms-model-conversion` **（当前）**
4. **测试生成** → 使用 `test-case-generation` skill
5. **验证** → 使用 `pytorch-mindspore-debugging` skill

**前置要求**：必须先完成解耦和 PyTorch 测试通过。  
**后置步骤**：完成后必须生成测试用例并运行验证。

---

## 完整 5 步流程参考

如需了解完整流程，请参考：`pytorch-mindspore-conversion` skill
