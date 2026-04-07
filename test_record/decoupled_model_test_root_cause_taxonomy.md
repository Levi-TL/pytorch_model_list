# 解耦 / MindSpore 模型测试失败根因分类与改进空间

本文对「单模型 `test_case` 失败」现象按**问题类型**归纳：典型表现、为何会如此、可改进方向。素材来自对多批失败用例的定位（含 llama / glm / detr / blenderbot / bark / bamba 及此前 cohere、clip、chinese_clip 等批次）。

---

## 1. 测试设计与实现范式混用（PyTorch ↔ MindSpore）

### 典型表现

- 用例标为 `@pytest.mark.pytorch`，却实例化 MindSpore 的 `nn.Dense` / `MatMul` 等，或将 `torch.Tensor` 传入 MindSpore 算子 → `Dense/MatMul` 报「期望 MindSpore Tensor，却得到 torch.Tensor」。
- 模型已按 MindSpore 习惯实现为 `construct`，测试仍调用 `forward()` → `Module missing forward` / `_forward_unimplemented`。
- 在 PyTorch 侧使用 MindSpore 类型：例如 `tensor.to(mindspore.float32)` → `to()` 参数组合非法。
- 一致性测试里，半边 PyTorch、半边 MindSpore，但未做 **显式转换**（numpy / 各自 Tensor），导致「两个都叫 Tensor 但不是同一类」。

### 为何会出现

- 解耦流水线可能**同一目录名**下并存 `decoupling_code`（名义上 PyTorch）与**已部分 Mint/MindSpore 化的建模**，而测试仍按「纯 PyTorch HuggingFace」编写。
- 多人维护或自动生成测试时，**marker（pytorch/mindspore）与真实 import 路径**未强制对齐。
- 一致性测试缺少**约定**：谁负责构造输入、谁负责比对、中间是否只走 numpy。

### 改进空间

| 方向 | 说明 |
|------|------|
| **测试分层** | `test_*_modeling.py` 仅测 `decoupling_code` + `torch`；`test_*_mindspore_modeling.py` 仅测 `mindspore_code` + `mindspore`。禁止在「pytorch」用例里 import `mindspore_code`。 |
| **CI / pre-commit** | 对 `test_case` 做简单静态检查：带 `pytorch` marker 的文件不得出现 `import mindspore`（可设例外列表）。 |
| **一致性模板** | 统一「双端 forward → numpy allclose」模板。参数与 buffer 拷贝规则写进 skill / 模板，避免手写混用。 |

---

## 2. MindSpore `Cell` 与模块容器约束

### 典型表现

- `nn.CellList` / `Sequential` 报错：子项「不是 `Cell` 的子类」（例如自定义 `GlmDecoderLayer` 仍继承 PyTorch 风格的 `GradientCheckpointingLayer` / `Module`）。
- `eval()`、`train()`、`named_parameters()` 等在 `nn.Cell` 上不存在或语义不同 → `AttributeError`。

### 为何会出现

- 转换或解耦时**只替换了算子**，未将**整棵继承体系**切到 `mindspore.nn.Cell`。
- 测试从 **HuggingFace + PyTorch** 抄用例，默认存在 `eval()` / `named_parameters()`。

### 改进空间

| 方向 | 说明 |
|------|------|
| **建模规范** | 凡放入 `CellList` 的层，必须显式继承 `nn.Cell`，`construct` 替代 `forward`。 |
| **轻量 stub** | 在 `utils.PreTrainedModel` 上提供 `eval()` → `set_train(False)`、`train(True/False)` 等薄封装（与 cohere 批次做法一致），减少测试与教程心智负担。 |
| **测试用词** | MindSpore 专用用例统一使用 `set_train(False)`，或在 stub 中适配 `eval()`。 |

---

## 3. API / 属性命名差异（Embedding、expand、dtype）

### 典型表现

- PyTorch `Embedding.weight` vs MindSpore 常用 `embedding_table` → 测试访问 `.weight` 失败。
- `Tensor.astype`（NumPy / MindSpore 习惯）出现在**仍当 PyTorch 张量**用的对象上 → `AttributeError`。
- `expand` / `broadcast_to` 参数个数或静态图推导与 PyTorch 不一致 → `The parameters number of the function is 2, but ... is 4` 等。

### 为何会出现

- 解耦时做**字面映射**（`.weight` → `.embedding_table`）未同步到**测试与文档**。
- MindSpore **图模式 / jit** 对某些变参算子更敏感，与 eager PyTorch 写法不完全等价。

### 改进空间

| 方向 | 说明 |
|------|------|
| **模型侧小封装** | 在 Cell 上提供只读属性 `weight` 指代 `embedding_table`，便于对齐 HF 心智（若不影响权重加载）。 |
| **expand 等写法** | 统一为图模式友好：`broadcast_to`、显式 `shape` 拼接、`tile` 等；复杂处写进 skill 的「MindSpore 避雷」条目。 |
| **dtype** | PyTorch 用 `.to(dtype)`；MindSpore 侧明确用 `mint`、`ops.cast` 或框架推荐 API，避免把 MS dtype 传给 `torch.Tensor.to()`。 |

---

## 4. 工具链与 Mint API  gaps

### 典型表现

- `mint` 未导入却使用 `mint.nn.Dropout` → `NameError`。
- `mint.silu` 等在当前版本不存在 → `External object has no attribute silu`。
- 部分算子/内核未注册（如环境或版本差异）→ `Arange` unregistered 等。

### 为何会出现

- 转换规则**按文档或高版本**书写，本地 MindSpore 版本不一致。
- `mint` 命名空间**未完整覆盖** numpy/torch 习惯用法，需回退到 `mindspore.ops`。

### 改进空间

| 方向 | 说明 |
|------|------|
| **兜底策略** | 在 `utils.ACT2FN` 或公共激活里优先 `ops.*`，文档中注明「mint 缺失时的回退」。 |
| **版本锁定** | 在 README / `test_record` 中记录验证过的 MS 版本；回归脚本打印 `mindspore.__version__`。 |
| **转换后检查** | 对 `mindspore_code` 跑一次「import + 简单 construct」冒烟，先于pytest。 |

---

## 5. 导入路径、包布局与 pytest 收集

### 典型表现

- `from .utils import` 在 `spec_from_file_location` 单文件加载下失败 → `attempted relative import with no known parent package`。
- `sys.path` 同时挂上 `decoupling_code` 与 `mindspore_code`，导致 `utils` / `logging` **被错误模块遮蔽**（例如 `from utils import logging` 解析到非预期实现）。
- 多个模型目录下同名的 `test_pytorch_mindspore_consistency.py` **一同收集** → import file mismatch。

### 为何会出现

- 解耦代码从 **package 内相对导入** 复制而来，而仓库测试采用 **`importlib` 按路径加载** 的扁平方式。
- pytest 默认按模块名去重，**同名测试模块**跨目录会冲突。

### 改进空间

| 方向 | 说明 |
|------|------|
| **配置约定** | 单模型配置文件中统一 `from utils import ...`（在已 `sys.path.insert` 到 `decoupling_code` / `mindspore_code` 前提下）。 |
| **批量跑测** | 每个模型 **单独进程或单独工作目录** 跑 `pytest models/<model>/test_case`，或使用现有 batch 脚本隔离。 |
| **可选** | 一致性文件名加上模型前缀，或合并进单一文件，避免 basename 冲突（权衡与模板简洁性）。 |

---

## 6. 导出表与测试期望不一致

### 典型表现

- 测试 `from modeling_xxx import DetrBackbone, DetrEncoder`，但当前 `modeling_detr` **未导出**这些符号 → `ImportError`。

### 为何会出现

- 模型文件做**裁剪/合并**后，**公开 API 面**缩小，测试仍按完整 transformers 结构编写。

### 改进空间

| 方向 | 说明 |
|------|------|
| **`__all__` / 文档** | 明确本仓库「支持对外 import 的符号列表」；测试只依赖该列表。 |
| **测试降级** | 若仅验证「代码可落盘、可 import 主干」，采用轻量模板测试（文件存在 + 配置加载）。 |

---

## 7. 高层能力缺失（generate、from_pretrained 等）

### 典型表现

- `BarkModel` 无 `generate()`，测试调用失败。
- `BlenderbotConfig` 测试依赖 `from_pretrained`，精简 `PreTrainedConfig` 未实现。

### 为何会出现

- 解耦目标是**可转换、可对照**，未必复刻 **HF 全套辅助 API**；测试从官方测试直接拷贝。

### 改进空间

| 方向 | 说明 |
|------|------|
| **测试与能力对齐** | 不测未承诺的能力；或 |
| **薄实现** | 在基类或 mixin 上提供最小 `from_pretrained`（读 json）、最小 `generate`（贪婪解码），并在 README 标明「仅用于测试 / 演示」。 |

---

## 8. 策略选择：轻量门禁 vs 深度单测

### 现象

- 同一批失败中，大量问题并非「数值错」，而是 **范式混用 + API 假设**；修建模成本远高于收紧测试边界。

### 改进空间

| 策略 | 适用 |
|------|------|
| **轻量测试** | `importlib` 加载配置 + 断言 `modeling_*.py` 存在 + 目录一致性；适合全模型门禁、每日回归。 |
| **深度单测** | 分 PyTorch 子集 / MindSpore 子集 + 统一张量与 `eval/set_train` 约定；适合核心模型与关键算子。 |

在文档与 skill 中写清：**默认推荐轻量**；深度测试准入条件（例如「decoupling_code 已确认 100% torch」「mindspore 全部 Cell」）。

---

## 附录：问题类型 → 快速对照表

| 类型 | 关键词 / 报错片段 |
|------|-------------------|
| 范式混用 | `torch.Tensor` + `Dense` / `MatMulExt`；`missing forward`；`mindspore.*.typing` + `to()` |
| Cell 约束 | `CellList` / `must be subclass of Cell`；无 `eval` |
| 命名 / 图友好 | `.weight`；`astype`；`expand` 参数个数 |
| Mint / 版本 | `mint is not defined`；`has no attribute silu`；kernel unregistered |
| 导入 / 收集 | `relative import with no known parent`；`import file mismatch` |
| 导出 / API 面 | `cannot import name` |
| 能力预期 | `generate`；`from_pretrained` |

---

*文档版本：与当前仓库解耦测试实践对齐；可随 skill / 模板更新增补案例链接（如 `failing_models_root_causes.json`）。*
