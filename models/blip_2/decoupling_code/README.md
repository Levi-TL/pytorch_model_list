# BLIP-2 解耦代码（纯 PyTorch）

完全解耦、可独立运行，无 transformers 依赖。作为 MindSpore 转换的源。

## 文件说明

| 文件 | 说明 |
|------|------|
| utils.py | 配置基类、输出结构、ACT2FN、PreTrainedModel、eager_attention_forward 等 |
| configuration_blip_2.py | Blip2Config / Blip2QFormerConfig / Blip2VisionConfig |
| modeling_blip_2.py | 完整模型结构 |
| auto_stub.py | AutoModelForCausalLM / AutoModelForSeq2SeqLM 占位 |

## 与 mindspore_code 对应

本目录下每个 .py 文件与 mindspore_code/ 下同名文件一一对应，可按 PyTorch_MindSpore_API_MAPPING.md 进行转换对比。
