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
