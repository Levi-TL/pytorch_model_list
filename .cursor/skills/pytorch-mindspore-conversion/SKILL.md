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

**最低 stub 基线（必须满足）**：
- `utils.py` 至少包含并可导入：`CONFIG_MAPPING`、`AutoConfig`、`AutoModel`、`PreTrainedConfig`、`PreTrainedModel`、`ModelOutput`。
- `Unpack` 必须支持泛型写法（`Unpack[T]`），否则会在类定义阶段报 `TypeError: 'type' object is not subscriptable`。
- 装饰器 stub（如 `use_kernelized_func` / `use_kernel_forward_from_hub`）必须返回“原样透传”的 decorator，不能返回 `None`。
- 若模型里引用了 `lazy_load_kernel`、`resolve_internal_import`、`is_torchdynamo_compiling`，`utils.py` 必须提供同名 stub。

**解耦强制检查（步骤 1 结束必须全部通过）**：
```bash
# A. 外部依赖残留检查（应为空）
rg "from transformers|import transformers|from diffusers|import diffusers" models/<model>/decoupling_code/

# B. 多级相对导入检查（应为空）
rg "from \\.\\.|import \\.\\." models/<model>/decoupling_code/

# C. 关键 stub 可导入检查（必须成功）
python - <<'PY'
import importlib.util, pathlib, sys
root = pathlib.Path("models/<model>/decoupling_code").resolve()
sys.path.insert(0, str(root))
u = __import__("utils")
need = ["CONFIG_MAPPING","AutoConfig","AutoModel","Unpack","use_kernelized_func","lazy_load_kernel"]
missing = [n for n in need if not hasattr(u, n)]
assert not missing, f"missing symbols: {missing}"
print("utils stub check ok")
PY
```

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

**新增门禁（必须执行）**：
- 若 `pytest -m pytorch` 失败于 `ImportError` / `TypeError`（类定义期），先修复 `utils.py` stub 和导入改写，不得跳过直接做步骤 3。
- 只有在 PyTorch 导入测试稳定通过后，才允许复制到 `mindspore_code/` 做映射转换。

**参考**：`models/blip_2/test_case/test_blip_2_config.py`、`test_blip_2_modeling.py`

---

## 步骤 3：转换（使用 `ms-model-conversion` skill）

> **📌 本步骤已提取为独立 skill**：`/ms-model-conversion`
> 
> 详细转换规则、映射表、校验命令请参考：`/ms-model-conversion`

**执行前**：必须先阅读 `ms-model-conversion` skill 的全部内容，了解：
- 核心转换规则（torch 清零、forward→construct、基础映射）
- 强制映射规则（nn 层必须用 mint.nn）
- 激活函数映射（F.xx → mint.nn.functional.xx）
- 7 项校验命令（必须全部通过）
- 10 项自检清单

**输入**：`decoupling_code/`  
**产出**：`models/<model>/mindspore_code/`

**处理顺序**：utils → configuration → modeling → auxiliary

**执行方式**：
1. 阅读 `ms-model-conversion` skill 了解完整规则
2. 按规则逐文件转换（torch→mint, forward→construct, nn→mint.nn 等）
3. **必须执行 7 项校验命令**（详见 `ms-model-conversion`）
4. 全部通过后，勾选 10 项自检清单
5. 进入步骤 4

**关键校验**（简要版，完整命令见 `ms-model-conversion`）：
```bash
# 必须全部为空
grep -r "from mindspore import nn$" mindspore_code/  # mint 导入检查
grep "nn\.(Embedding|LayerNorm|Dropout|Linear)" mindspore_code/ | grep -v "mint\.nn"  # nn 层混用
grep "mint\.(gelu|relu|silu|softmax)" mindspore_code/  # 激活函数错误用法
grep "ops\.(matmul|transpose|cat|zeros)" mindspore_code/  # ops 混用
grep "torch\." mindspore_code/  # torch 残留
grep "def forward(" mindspore_code/  # forward 未改 construct
```

**规则速查**：
| 项目 | 正确 | 错误 |
|------|------|------|
| 导入 | `from mindspore import nn, mint` | `from mindspore import nn` |
| nn 层 | `mint.nn.Embedding/LayerNorm/Dropout/Linear` | `nn.Embedding/LayerNorm/Dropout/Linear` |
| 激活函数 | `mint.nn.functional.gelu/relu/softmax` | `mint.gelu/mint.relu/mint.softmax`（不存在） |
| 张量操作 | `mint.matmul/cat/transpose/zeros` | `ops.matmul/cat/transpose/zeros` |
| 方法名 | `def construct(` | `def forward(` |
| torch | `mint.ones/zeros/tensor` | `torch.ones/zeros/tensor` |

**⚠️ 注意**：Dropout 用 `p=` 参数（丢弃概率），LayerNorm 用 `eps=` 参数。

**详细规则、完整校验命令、自检清单**：👉 **请阅读 `/ms-model-conversion` skill**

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