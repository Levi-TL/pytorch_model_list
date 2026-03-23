---
name: pytorch-mindspore-conversion
description: Converts PyTorch model code to MindSpore by direct LLM-driven edits. Use when converting HuggingFace/transformers models to MindSpore, decoupling transformers dependencies, applying API mappings, or generating comparison tests. No agent scripts—the LLM performs all edits.
---

> ⚠️ **强制执行规则（必读）**
> 
> 本 skill **必须由当前 LLM 直接执行所有步骤**，**严禁**使用 sub agent/task 工具代理执行。
> 
> 原因：转换过程需要在每个步骤后立即执行校验命令（如 `rg "torch\."`），sub agent 会跳过这些检查，导致质量失控。
> 
> ❌ 错误做法：调用 Task/subagent 工具让其他 agent 执行转换  
> ✅ 正确做法：当前 LLM 亲自读取源文件 → 修改 → 写入 → 执行校验命令

---

# PyTorch → MindSpore 转换（LLM 直接执行）

本 skill 指导 LLM 通过直接读写代码完成转换，不依赖 Agent 脚本。按顺序执行各步骤。

## 流程

1. **解耦**：将第三方库（transformers、diffusers 等）依赖抽离为本地 utils
2. **解耦后 PyTorch 测试与调试**：生成并运行 PyTorch 用例，确保解耦正确后再进入转换
3. **转换**：torch → mint，按映射规则逐文件替换
4. **测试生成**：生成完整 5 类测试（含 MindSpore 与一致性）
5. **验证**：运行测试并分析失败

---

## 步骤 1：解耦

将依赖第三方库的 PyTorch 模型拆解为纯 PyTorch 代码，去除 transformers、diffusers 等外部依赖。

**输入**：源库下的 `.py` 文件（如 `transformers/models/<model>/` 或 `diffusers/pipelines/<model>/`）

**产出**：`models/<model>/decoupling_code/`

**规则**：
- 创建 `utils.py`：实现所有被引用的基类与工具（如 PreTrainedConfig/PreTrainedModel、ModelMixin/ConfigMixin 等）
- 外部包导入 → 删除或替换为本地实现；包内相对导入（`from ...`）→ 改为 `from .utils import ...`
- 按需增加 stub：transformers 用 `auto_stub.py`（AutoModel 等）；diffusers 可加 `schedulers_stub.py` 等
- 输出结构随源模型变化，核心是**所有依赖均在 decoupling_code 内实现**

**校验**：`grep -rE "transformers|diffusers|<your_lib>" decoupling_code/` 和 `grep -r "from \.\.\." decoupling_code/` 均无匹配

**完整说明**：`docs/DECOUPLING_README.md`

**参考**：`models/blip_2/decoupling_code/`、`tools/templates/decouple_utils.py`

---

## 步骤 2：解耦后 PyTorch 测试与调试

**目标**：确保解耦后的 PyTorch 模型可正确运行，避免将错误输入传给 MindSpore 转换。

**产出**：`models/<model>/test_case/` 中先完成 PyTorch 相关测试

1. 生成 `test_<model>_config.py`、`test_<model>_modeling.py`（用例通过 `sys.path` 指向 `decoupling_code`）
2. 运行 `pytest models/<model>/test_case -m pytorch -v`
3. 若失败，调试 `decoupling_code/` 直至通过
4. **必须通过后**再进入步骤 3 转换

**参考**：`models/blip_2/test_case/test_blip_2_config.py`、`test_blip_2_modeling.py`

---

## 步骤 3：转换

**执行前**：必须阅读 `PyTorch_MindSpore_API_MAPPING.md` 第 0.3.1 节（一对一映射约束）、第 0.5 节（强制规则）、第 0.6 节（转换检查清单）、第 2–3 节（层与张量映射）、第 8.1 节（易错点），按表逐项转换，**不得删减 docstring 或精简实现**。

**输入**：`decoupling_code/`  
**产出**：`models/<model>/mindspore_code/`

**处理顺序**：utils → configuration → modeling → auxiliary

**torch 必须彻底清零**（三处均需处理，否则视为转换未完成）：
| 范围 | 要求 | 示例 |
|------|------|------|
| **可执行代码** | 所有 `torch.xxx`、`@torch.no_grad`、`torch.inference_mode` 等一律改为 `mint.xxx` 或移除；不得出现 `import torch` / `from torch` | `torch.ones_like(x)` → `mint.ones(x.shape, dtype=x.dtype)`；`torch.tensor(..., device=)` → `mint.tensor(..., dtype=)` 并去掉 device |
| **类型注解** | 参数/返回值中的 `torch.Tensor`、`torch.LongTensor` 等改为 `Tensor` 或 `mindspore.Tensor`（可从 mindspore 导入） | `def f(x: torch.FloatTensor)` → `def f(x: Tensor)` |
| **Docstring / 示例** | docstring 与示例代码中的 `torch.FloatTensor`、`torch.LongTensor`、`>>> import torch`、`>>> torch.xxx` 等改为「Tensor」或 MindSpore 等价描述/示例，避免残留 torch 字样导致误判 | 可统一写为「`Tensor` of shape (...)」；示例改为 MindSpore 或删除/标注为 PyTorch 示例 |

**方法名**：所有 `def forward(` 必须改为 `def construct(`，**不允许** mindspore_code 中出现 `def forward(`。

**强制映射规则**（不得违反）：

| 类别 | 正确 | 勿用 |
|------|------|------|
| 全连接层 | `mint.nn.Linear(in, out, bias=...)` | `nn.Dense`、`has_bias` |
| 张量操作 | `mint.cat/matmul/softmax/transpose/zeros/ones/randn` | `ops.cat`、`ops.matmul` 等 |
| masked_scatter | `tensor.masked_scatter(mask, source)` | 自定义 `masked_scatter` 函数 |
| 导入 | `from mindspore import nn, mint` | 仅用 `ops` 替代 `mint` |

**⚠️ 关键：nn 层必须统一使用 mint.nn（不得混用）**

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

**激活函数必须使用 mint.nn.functional（严禁直接使用 mint.xx）**：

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

**必须导入 mint 的检查**：
```python
# ✅ 正确
from mindspore import nn, mint

# ❌ 错误（会导致使用 nn.Embedding 等非 mint 接口）
from mindspore import nn
```

**一对一映射**（必须遵守）：
- 源文件 N 个类 → 目标文件 N 个类；N 个方法 → N 个方法
- 不删除、不合并类或方法； docstring 结构保留，仅将其中 torch 相关表述改为 Tensor/MindSpore
- 目标文件行数应与源文件接近（通常相差 < 15%），结构逐块对应

**基础映射**：`nn.Module` → `nn.Cell`；`forward` → `construct`；`torch.` → `mint.`；`device=` / `requires_grad=` / `torch.jit.is_tracing()` → 移除

**易错**：`mint.cat`（勿用 concat）；`mint.zeros((...))` 需 tuple；dtype 用 `mindspore.int32` 勿用 `mint.int64`

**规则源**：`PyTorch_MindSpore_API_MAPPING.md`；**速查**：`.cursor/skills/pytorch-mindspore-conversion/reference.md`

**校验**（**必须执行且全部通过**后方可进入步骤 4；若任一项有输出则回到步骤 3 补全）：

```bash
# 1. torch 与 forward 残留（必须为空）
rg "torch\.|def forward\(" models/<model>/mindspore_code/   # 无匹配
rg "import torch|from torch" models/<model>/mindspore_code/ # 无匹配

# 2. 强制规则
rg "ops\.(cat|matmul|softmax|transpose|zeros|ones|randn|cast|broadcast)" models/<model>/mindspore_code/  # 应为空
rg "nn\.Dense|has_bias" models/<model>/mindspore_code/  # 应为空

# 3. 一对一映射（逐文件对比 modeling_*.py）
grep -c "^class " models/<model>/decoupling_code/modeling_*.py models/<model>/mindspore_code/modeling_*.py  # 类数应相同
wc -l models/<model>/decoupling_code/modeling_*.py models/<model>/mindspore_code/modeling_*.py  # 行数接近，mindspore ≥ decoupling 的 85%
```

---

## 步骤 4：测试生成

**产出**：`models/<model>/test_case/`（补全步骤 2 未生成的 MindSpore 与一致性测试）

**必须生成的 5 个测试文件**（缺一不可；步骤 2 已生成的 1–2 可跳过创建，但清单中必须存在）：
| # | 文件名 | 说明 |
|---|--------|------|
| 1 | `test_<model>_config.py` | PyTorch 配置 |
| 2 | `test_<model>_modeling.py` | PyTorch modeling |
| 3 | `test_<model>_mindspore_config.py` | MindSpore 配置 |
| 4 | `test_<model>_mindspore_modeling.py` | MindSpore modeling |
| 5 | `test_pytorch_mindspore_consistency.py` | PyTorch 与 MindSpore 一致性对比 |

**完成门控**（进入步骤 5 前必须满足）：
- 在 `models/<model>/test_case/` 下列出上述 5 个文件，缺任一则不得进入步骤 5，必须先补全缺失的测试文件。
- 若之前未严格做步骤 3 校验，此处应再次执行步骤 3 的 `rg "torch\.|def forward\(" mindspore_code/`；若有匹配，必须先回退到步骤 3 完成 torch 清零与 `forward` → `construct`，再继续步骤 4/5。

**参考**：
- 测试用例生成详细指南：`test-case-generation` skill
- 完整示例：`models/blip_2/test_case/`、`models/bert/test_case/`
- 用例需用 `sys.path` 指向 `decoupling_code` 和 `mindspore_code`，使用 `@pytest.mark.pytorch` / `@pytest.mark.mindspore` / `@pytest.mark.consistency`。

---

## 步骤 5：验证

运行：
```bash
pytest models/<model>/test_case -m pytorch -v
pytest models/<model>/test_case -m mindspore -v
pytest models/<model>/test_case -m consistency -v
```

失败时：
- **框架问题** → 使用 `pytorch-mindspore-debugging` skill 进行系统调试，定位问题后写入 `issue_repro_examples/issue_N_*.py`，登记 `issue_list.md`
- **映射问题** → 补充 `PyTorch_MindSpore_API_MAPPING.md`

**调试指南**：一致性测试失败时，请严格遵循 `pytorch-mindspore-debugging` skill 中的四步调试法：
1. 检查权重复制完整性
2. 修复命名映射问题
3. 逐层定位差异来源
4. 单算子验证确认

完整调试方法、工具函数和决策流程请参考该 skill。

---

## 输出结构

```
models/<model>/
├── decoupling_code/
├── mindspore_code/
├── test_case/     # 必须包含上述 5 个测试文件
└── bug_reports/   # 可选，失败时生成
```

---

## 常见遗漏与自检（避免 mindspore_code 残留 torch / 缺测例）

转换时若未严格按步骤 3、4 执行，会出现以下问题，**必须在步骤 3 结束和步骤 4 结束时分两次自检**：

| 问题 | 自检方法 | 处理 |
|------|----------|------|
| mindspore_code 中仍有可执行代码使用 `torch.`（如 `torch.ones_like`、`torch.tensor`、`torch.no_grad`） | `rg "torch\.|import torch|from torch" mindspore_code/` 应为空 | 回到步骤 3，将全部改为 `mint.*` 或移除 |
| 仍有 `def forward(` 未改为 `construct` | `rg "def forward\(" mindspore_code/` 应为空 | 全部改为 `def construct(` |
| docstring/类型注解中残留 `torch.FloatTensor`、`torch.LongTensor` 等 | 同上 rg，或人工抽查 | 类型注解改为 `Tensor`；docstring 改为「Tensor」或 MindSpore 示例 |
| 未生成 MindSpore 测例或一致性测例 | 检查 `test_case/` 是否包含 `test_*_mindspore_config.py`、`test_*_mindspore_modeling.py`、`test_pytorch_mindspore_consistency.py` | 在步骤 4 中补全上述 3 个文件（若步骤 2 已生成 1–2，则共 5 个文件齐全） |

完成步骤 3 后**必须**运行一次校验命令；完成步骤 4 后**必须**确认 5 个测试文件均存在，再进入步骤 5。

---

## 附录：转换完成自检清单（必须全部勾选）

**步骤 3 结束时（转换完成）必须执行：**

- [ ] **mint 导入检查**：所有 `from mindspore import nn` 已改为 `from mindspore import nn, mint`
- [ ] **层接口统一检查**：没有直接使用 `nn.Embedding`、`nn.LayerNorm`、`nn.Dropout`、`nn.Linear`（必须用 `mint.nn`）
- [ ] **Dropout 参数检查**：所有 `mint.nn.Dropout` 使用 `p=` 参数（如 `p=config.dropout`），而非 `keep_prob=`
- [ ] **LayerNorm 参数检查**：`mint.nn.LayerNorm` 使用 `eps=` 参数，而非 `epsilon=`
- [ ] **激活函数检查**：使用 `mint.nn.functional.xx`（如 `F.gelu`、`F.relu`），而非 `mint.gelu`、`mint.relu`（这些接口不存在）
- [ ] **张量操作检查**：使用 `mint.matmul/transpose/cat/zeros/ones`，而非 `ops.xxx`
- [ ] **torch 清零检查**：`rg "torch\.|import torch|from torch" mindspore_code/` 无匹配
- [ ] **forward 改名检查**：`rg "def forward\(" mindspore_code/` 无匹配

**步骤 4 结束时（测试生成完成）必须执行：**

- [ ] **测试文件齐全**：`test_case/` 包含 5 个文件（config/modeling/mindspore_config/mindspore_modeling/consistency）
- [ ] **PyTorch 测试通过**：`pytest test_case -m pytorch` 全部通过
- [ ] **MindSpore 测试运行**：`pytest test_case -m mindspore` 已运行（失败需记录原因）
- [ ] **一致性测试运行**：`pytest test_case -m consistency` 已运行

**步骤 5 结束时（验证完成）必须执行：**

- [ ] **状态更新**：`CONVERSION_STATUS.json` 已更新该模型状态为 "done"
- [ ] **代码提交**：所有更改已 `git add` 并 `git commit`

---

**快速自检命令**（步骤 3 结束前必须全部通过）：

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

以上 7 项检查**必须全部为空**方可进入步骤 4。若任一项有输出，返回步骤 3 修复。
