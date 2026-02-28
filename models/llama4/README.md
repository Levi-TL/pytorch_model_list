# Llama4 模型转换与验证

按照 [设计文档](../../设计文档.md) 对 `../transformers/src/transformers/models/llama4` 进行**解耦 → 转换 → 验证**。

## 目录结构

```
models/llama4/
├── README.md
├── decoupling_code/          # 解耦后纯 PyTorch（不依赖 transformers）
│   ├── __init__.py
│   ├── configuration_llama4.py
│   ├── modeling_llama4.py
│   └── utils.py
├── mindspore_code/           # 按 PyTorch_MindSpore_API_MAPPING.md 由 decoupling_code 转换
│   ├── README.md
│   ├── configuration_llama4.py
│   ├── modeling_llama4.py    # 占位 + RMSNorm/L2Norm/MLP 示例转换
│   └── utils.py
└── test_case/
    ├── __init__.py
    ├── test_llama4.py        # 配置验证用例（decoupling_code）
    ├── test_llama4_mindspore_config.py  # 配置验证（mindspore_code，不依赖 mindspore 运行时）
    ├── test_modeling_llama4.py # 解耦 modeling 导入与前向 shape 验证
    └── test_pytorch_mindspore_consistency.py  # PyTorch vs MindSpore 数值一致（mindspore 可选，未装则跳过）
```

## 已完成

1. **配置与工具解耦**
   - `configuration_llama4.py`：已解耦，仅依赖本地 `utils.PreTrainedConfig`、`RopeParameters`。
   - `utils.py`：提供 Cache、ACT2FN、create_causal_mask、ROPE_INIT_FUNCTIONS、ALL_ATTENTION_FUNCTIONS、PreTrainedModel、GenerationMixin、logging、capture_outputs、auto_docstring、init 等占位/实现，供 modeling 使用。
2. **modeling_llama4.py 解耦**
   - 从 `../transformers/.../llama4/modeling_llama4.py` 迁入并替换为从本目录 `utils` / `configuration_llama4` 导入；`Unpack` 使用 `typing`/`typing_extensions`。
3. **测试用例**
   - `test_llama4.py`：对 `Llama4Config`、`Llama4TextConfig`、`Llama4VisionConfig` 的默认/自定义初始化及类型做验证。
   - `test_modeling_llama4.py`：解耦 modeling 的导入检查，以及最小配置下 `Llama4TextModel` 前向输出 shape 验证。
   - `test_llama4_mindspore_config.py`：校验 `mindspore_code` 配置与 decoupling 行为一致（不依赖 mindspore 运行时）。
4. **mindspore_code 占位与基础转换**
   - `utils.py`：PreTrainedConfig、RopeParameters、ModelOutput、Cache 等（与 decoupling 对齐）。
   - `configuration_llama4.py`：与 decoupling 配置结构一致，依赖 `utils`。
   - `modeling_llama4.py`：占位 + 示例（`Llama4TextRMSNorm`、`Llama4TextL2Norm`、`Llama4TextMLP` 已按映射规则转换为 Cell）。
5. **PyTorch vs MindSpore 数值一致性**
   - `test_pytorch_mindspore_consistency.py`：相同输入与权重下对比 `Llama4TextRMSNorm`、`Llama4TextL2Norm`、`Llama4TextMLP` 输出（需安装 mindspore，未装则跳过）。

## 待完成

1. **modeling 全量转换**  
   `mindspore_code/modeling_llama4.py` 当前仅含占位与示例（`Llama4TextRMSNorm`、`Llama4TextL2Norm`、`Llama4TextMLP`）。需按 `PyTorch_MindSpore_API_MAPPING.md` 将 `decoupling_code/modeling_llama4.py` 中其余类逐类转换为 Cell 并补全。
2. **测试用例扩展**  
   对 mindspore 版本增加更多层的数值一致性用例及完整模型的 shape/中间结果对比（需安装 mindspore）。

## 运行验证

在项目根目录执行：

```bash
# 仅跑 llama4 用例
pytest models/llama4/test_case/ -v

# 从 models/llama4 目录跑
cd models/llama4 && pytest test_case/ -v
```

依赖：`torch`、`pytest`。
