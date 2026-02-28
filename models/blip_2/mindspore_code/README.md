# BLIP-2 MindSpore 侧代码

依据 [PyTorch_MindSpore_API_MAPPING.md](../../PyTorch_MindSpore_API_MAPPING.md) 由 `decoupling_code/` 转换。

## 当前状态

| 文件 | 说明 | 状态 |
|------|------|------|
| utils.py | 配置、输出结构（BaseModelOutput / BaseModelOutputWithPooling） | 已就绪 |
| configuration_blip_2.py | Blip2Config / Blip2QFormerConfig / Blip2VisionConfig | 已就绪 |
| modeling_blip_2.py | 模型结构 | Vision + QFormer + Blip2Model + Blip2ForConditionalGeneration 已转换 |

## 转换规则速查

- `nn.Module` → `nn.Cell`
- `forward` → `construct`
- `torch.*` → `mint.*`
- `dim=` → `axis=`；`keepdim=` → `keep_dims=`
- `nn.Linear` → `mint.nn.Linear`

## 后续工作

可补充 **generate** 接口与 PyTorch vs MindSpore 数值一致性用例（需权重转换与 MindSpore 环境）。
