# PyTorch 模型解耦说明

## 概述

**解耦**：将依赖第三方库的 PyTorch 模型拆解为**纯 PyTorch 代码**，使其可在仅安装 `torch` 的环境下运行，去除对 transformers、diffusers 等框架的依赖。

**适用场景**：HuggingFace transformers、diffusers、以及其他封装了 PyTorch 的模型库。

## 目标

- **零第三方依赖**：去掉所有 `from transformers`、`from diffusers` 等外部包导入
- **可独立运行**：在仅安装 torch 的环境下能导入并执行
- **自包含**：所需基类、工具函数在本地实现
- **逻辑不变**：模型结构与接口与原实现一致

## 通用规则

### 导入处理原则

1. **外部包导入** → 删除或替换为本地实现
2. **包内相对导入**（`from ...`、`from ..`）→ 改为本目录内导入（`from .utils` 等）
3. **被引用的基类/工具** → 在 `utils.py` 或对应 stub 中实现

### 常见库的典型替换

| 源库 | 典型导入 | 处理方式 |
|------|----------|----------|
| **transformers** | PreTrainedConfig、PreTrainedModel、ModelOutput、ACT2FN、Cache | 在 `utils.py` 实现 |
| **transformers** | AutoModel、AutoModelForCausalLM | 在 `auto_stub.py` 提供占位 |
| **diffusers** | ModelMixin、ConfigMixin、schedulers 等 | 在 `utils.py` 或专用模块实现 |
| **通用** | 日志、配置基类 | 在 `utils.py` 实现 |

### 输出文件

- **`utils.py`**（必须）：实现所有被引用的基类与工具
- **`*_stub.py`**（按需）：如 AutoModel、Scheduler 等需占位时
- **模型相关文件**：configuration、modeling、processing 等，仅从本地模块导入

## 输出结构

```
decoupling_code/
├── utils.py              # 必须
├── configuration_xxx.py  # 或 config_xxx.py
├── modeling_xxx.py       # 或 unet_xxx.py、vae_xxx.py 等
├── auto_stub.py          # transformers AutoModel 等占位（按需）
├── schedulers_stub.py    # diffusers 调度器占位（按需）
├── processing_*.py       # 视模型而定
└── __init__.py
```

结构随源模型不同而变化，核心是：**所有依赖均在 decoupling_code 内实现**。

## 验证

```bash
# 1. 无目标库残留（按实际使用库替换）
grep -rE "transformers|diffusers|<your_lib>" decoupling_code/
# 期望：无结果

# 2. 无跨包相对导入
grep -r "from \.\.\." decoupling_code/
# 期望：无结果

# 3. 可导入
cd models/<model>/
python -c "from decoupling_code.modeling_xxx import *"  # 或对应主模块
# 期望：无 ImportError
```

## 参考

- **transformers 示例**：`models/blip_2/decoupling_code/`
- **模板**：`tools/templates/decouple_utils.py`、`tools/templates/auto_stub.py`
