# Llama4 MindSpore 侧代码

依据 [PyTorch_MindSpore_API_MAPPING.md](../../PyTorch_MindSpore_API_MAPPING.md) 由 `decoupling_code/` 转换而来。

## 目录与状态

| 文件 | 说明 | 状态 |
|------|------|------|
| `utils.py` | 配置与输出结构（PreTrainedConfig、RopeParameters、ModelOutput、Cache 等） | 已就绪 |
| `configuration_llama4.py` | Llama4Config / Llama4TextConfig / Llama4VisionConfig | 已就绪 |
| `modeling_llama4.py` | 模型结构 | 占位 + 示例（`Llama4TextRMSNorm`、`Llama4TextL2Norm`、`Llama4TextMLP` 已按映射转换） |

## 转换规则速查

- `nn.Module` → `nn.Cell`
- `forward` → `construct`
- `torch.*` → `mint.*`（`import mindspore.mint as mint`）
- `dim=` → `axis=`；`keepdim=` → `keepdims=`
- `nn.Linear` → `mint.nn.Linear`
- `nn.Parameter(torch.ones(...))` → `Parameter(mint.ones(...), name="...")`

完整规则见项目根目录 `PyTorch_MindSpore_API_MAPPING.md`。

## 后续工作

1. 将 `decoupling_code/modeling_llama4.py` 中其余类按上述规则逐类转换为 Cell，并填入本目录 `modeling_llama4.py`（或拆分为多文件）。
2. 在 `test_case/` 中增加更多 MindSpore 与 PyTorch 的数值/形状一致性用例（已有 `Llama4TextRMSNorm` 一致性测试，需安装 mindspore，未装则跳过）。

## 依赖

- `mindspore`（含 `mint` 接口）
