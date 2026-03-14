# PyTorch-MindSpore 转换 Skill 完善方案

## 1. 问题现象（以 blip_2 为例）

在 `models/blip_2/` 下发现两类问题：

### 1.1 未生成 MindSpore 用例

- **现状**：`test_case/` 下仅有 `test_blip_2_config.py`、`test_blip_2_modeling.py`（PyTorch），缺少：
  - `test_blip_2_mindspore_config.py`
  - `test_blip_2_mindspore_modeling.py`
  - `test_pytorch_mindspore_consistency.py`
- **原因**：步骤 4「测试生成」未强制要求 5 个文件齐全，也未在流程中设置「完成门控」检查。

### 1.2 MindSpore 代码中仍含 torch 调用

- **现状**：`mindspore_code/modeling_blip_2.py` 中仍存在：
  - **可执行代码**：`torch.tensor(...)`、`torch.ones_like(...)`、`torch.ones(...)`、`torch.cat(...)`、`torch.matmul(...)`、`@torch.no_grad()`、`torch.nn.functional.softmax`、`torch.cuda.device_count()` 等；
  - **方法名**：仍为 `def forward(`，未改为 `def construct(`；
  - **类型注解**：大量 `torch.LongTensor`、`torch.FloatTensor` 等；
  - **Docstring/示例**：文档与示例中大量 `torch.FloatTensor`、`>>> import torch`、`>>> with torch.inference_mode():` 等。
- **原因**：步骤 3 未明确要求「torch 清零」覆盖 docstring/类型注解/示例，且转换后未强制执行校验命令并禁止在未通过时进入步骤 4。

## 2. 已做的 Skill 完善

对 `.cursor/skills/pytorch-mindspore-conversion/SKILL.md` 做了如下修改，避免同类问题再次出现。

### 2.1 步骤 3：明确「torch 必须彻底清零」的三处范围

- **可执行代码**：所有 `torch.xxx`、`@torch.no_grad`、`import torch` 等一律改为 `mint.xxx` 或移除，并给出示例。
- **类型注解**：`torch.Tensor` / `torch.LongTensor` 等改为 `Tensor` 或 `mindspore.Tensor`。
- **Docstring/示例**：文档与示例中的 torch 表述改为「Tensor」或 MindSpore 等价描述，避免残留 torch。

并明确：所有 `def forward(` 必须改为 `def construct(`，不允许在 mindspore_code 中保留 `def forward(`。

### 2.2 步骤 3：校验必做且通过才能进入步骤 4

- 校验命令改为针对 `models/<model>/mindspore_code/` 的明确路径，并增加 `import torch|from torch` 检查。
- 明确写出：**必须执行且全部通过**后方可进入步骤 4；若有任一项有输出则回到步骤 3 补全。

### 2.3 步骤 4：强制 5 个测试文件清单与完成门控

- 用表格列出必须存在的 5 个文件名及说明，缺一不可。
- 增加**完成门控**：
  - 进入步骤 5 前必须确认 `test_case/` 下 5 个文件齐全，缺则先补全；
  - 若此前未严格做步骤 3 校验，在此处再次执行 `rg "torch\.|def forward\(" mindspore_code/`，若有匹配则先回退步骤 3 再继续。

### 2.4 新增「常见遗漏与自检」小节

- 汇总：可执行代码残留 torch、未改 construct、docstring/类型注解残留、缺 MindSpore/一致性测例。
- 对每类问题给出自检命令与处理方式。
- 强调：步骤 3 结束后必须跑一次校验；步骤 4 结束后必须确认 5 个测试文件均存在，再进入步骤 5。

## 3. 后续使用建议（避免再次出现同类问题）

1. **严格按顺序执行**：步骤 3 做完后立即运行 Skill 中的校验命令，不通过则不进入步骤 4。
2. **步骤 4 按清单补全**：对照 5 个测试文件名逐项检查 `test_case/`，缺哪个就补哪个，再进入步骤 5。
3. **可选：在 CI 或本地脚本中固化检查**：
   - `rg "torch\.|def forward\(" models/<model>/mindspore_code/` 必须无匹配；
   - `test_case/` 下必须存在 `test_*_mindspore_config.py`、`test_*_mindspore_modeling.py`、`test_pytorch_mindspore_consistency.py`（与步骤 2 的 2 个合计 5 个文件）。
4. **对已有模型（如 blip_2）的修复**：
   - 先按步骤 3 的「torch 清零」与 `forward` → `construct` 修完 `mindspore_code/`，再跑校验通过；
   - 再按步骤 4 补全 3 个缺失的测试文件，使 5 个文件齐全；
   - 最后运行步骤 5 的 pytest 验证。

以上方案已写入 Skill，后续转换按更新后的 SKILL.md 执行即可降低「未生成 MindSpore 用例」和「MindSpore 代码残留 torch」的重复发生概率。
