# BLIP-2 模型解耦、转换与验证

按照 [design_doc.md](../../design_doc.md) 对 `transformers/src/transformers/models/blip_2` 进行**解耦 → 转换 → 验证**。

- **模型解耦模块**：`decoupling_code/`（即设计文档中的 pytorch_code，解耦后纯 PyTorch，不依赖 transformers）
- **模型转换模块**：`mindspore_code/`（按 PyTorch_MindSpore_API_MAPPING.md 由解耦代码转换）
- **测试用例生成模块**：`test_case/`（实例化模型 + 合理输入，确保可执行；后续可扩展为参数控制 PyTorch/MindSpore 双流程）

## 目录结构

```
models/blip_2/
├── README.md
├── decoupling_code/          # 解耦后纯 PyTorch（对应 design_doc 的 pytorch_code）
│   ├── __init__.py
│   ├── configuration_blip_2.py
│   ├── modeling_blip_2.py
│   ├── auto_stub.py          # 占位：替代 AutoModelForCausalLM / AutoModelForSeq2SeqLM
│   └── utils.py
├── mindspore_code/           # 按 PyTorch_MindSpore_API_MAPPING.md 转换（含 Blip2MLP 示例）
│   ├── __init__.py
│   ├── configuration_blip_2.py
│   ├── modeling_blip_2.py
│   └── utils.py
└── test_case/
    ├── __init__.py
    ├── test_blip_2_config.py             # 解耦配置验证
    ├── test_blip_2_mindspore_config.py   # MindSpore 配置验证
    ├── test_blip_2_modeling.py           # 解耦 modeling 导入与前向 shape 验证
    └── test_blip_2_mindspore_modeling.py # MindSpore modeling 前向 shape 验证（需 MindSpore）
```

## 已完成

1. **模型解耦**
   - **configuration_blip_2.py**：从 transformers 解耦，仅依赖本地 `utils.PreTrainedConfig`；用 `Blip2TextConfig` + `CONFIG_MAPPING` 替代 `AutoConfig` / `CONFIG_MAPPING["opt"]`。
   - **utils.py**：提供 PreTrainedConfig、ModelOutput、ACT2FN、PreTrainedModel、GenerationMixin、logging、capture_outputs、OutputRecorder、filter_out_non_signature_kwargs、apply_chunking_to_forward、torch_int、BaseModelOutput*、CausalLMOutputWithPast、Seq2SeqLMOutput 等。
   - **modeling_blip_2.py**：从 transformers 迁入，所有 `...` 导入改为从本目录 `utils`、`configuration_blip_2`、`auto_stub` 导入；`Unpack` 使用 `typing`/`typing_extensions`；语言模型使用 **auto_stub** 占位（`AutoModelForCausalLM` / `AutoModelForSeq2SeqLM` 返回最小可用的 _StubLM）。
2. **mindspore_code 占位**
   - **utils.py**：PreTrainedConfig、logging。
   - **configuration_blip_2.py**：与 decoupling 配置结构一致，依赖 `utils`。
3. **测试用例**
   - **test_blip_2_config.py**：Blip2VisionConfig、Blip2QFormerConfig、Blip2Config 的默认/自定义初始化。
   - **test_blip_2_mindspore_config.py**：MindSpore 侧配置与解耦配置结构一致校验（不依赖 MindSpore 运行时）。
   - **test_blip_2_modeling.py**：解耦 modeling 导入，Blip2VisionModel / Blip2QFormerModel / Blip2Model.get_qformer_features 前向输出 shape 验证。
   - **test_blip_2_mindspore_modeling.py**：MindSpore 侧 Blip2VisionModel / Blip2QFormerModel / Blip2Model / Blip2ForConditionalGeneration 前向 shape 与 loss 验证（需 MindSpore 环境，缺则跳过）。

## 待完成

1. **modeling 转 MindSpore**：已完成 Vision + QFormer + Blip2Model + Blip2ForConditionalGeneration。
2. **测试用例扩展**：可补充 PyTorch vs MindSpore 数值一致性用例（需权重转换与 MindSpore 环境）。

## 运行验证

在项目根目录执行：

```bash
pytest models/blip_2/test_case/ -v
```

依赖：`torch`、`pytest`。
