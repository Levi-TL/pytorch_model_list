# PyTorch → MindSpore 接口转换用例

本目录为 **BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md** 中「十二、总结」所列接口的对照用例，每个文件对应一类无法直接映射的接口。

## 文件与接口对应

| 文件 | 原（PyTorch） | 现（MindSpore） |
|------|----------------|-----------------|
| `case_size_vs_shape.py` | `x.size()` / `x.size(1)` | `x.shape` / `x.shape[1]` |
| `case_view_vs_reshape.py` | `x.view(...)` | `x.reshape(...)` |
| `case_contiguous.py` | `x.contiguous()` | `x.copy()` 或删除 |
| `case_to_vs_astype.py` | `x.to(dtype)` | `x.astype(dtype)` |
| `case_permute_vs_transpose.py` | `x.permute(2,0,3,1,4)` | `x.transpose(2,0,3,1,4)` |
| `case_transpose_negative_indices.py` | `key.transpose(-1,-2)`（4D） | `key.transpose(0,1,3,2)` |
| `case_layernorm_normalized_shape.py` | `nn.LayerNorm(dim, eps=...)` | `mint.nn.LayerNorm([dim], eps=...)` |
| `case_expand_vs_broadcast_to.py` | `x.expand(...)` / `expand((1,-1))` | `mint.broadcast_to(...)` / `reshape(1,-1)` 等 |
| `case_zeros_signature.py` | `torch.zeros(2, 3)` | `mint.zeros((2, 3))` |

## 每个文件结构

1. **run_pytorch()**：PyTorch 下可运行成功的用例。
2. **run_mindspore_direct_fail()**：按「一对一」直接转换到 MindSpore 后预期会失败的用例（演示为何不能直接映射）。
3. **run_mindspore_equivalent_ok()**：经等价规避后在 MindSpore 上运行成功的用例。

## 运行方式

- 运行单个用例：`python docs/conversion_api_cases/case_xxx.py`
- 运行全部用例：在项目根目录执行  
  `for f in docs/conversion_api_cases/case_*.py; do python "$f"; done`

需安装：`torch`（可选，用于 1）、`mindspore` 及兼容层 `mint`（用于 2、3）。
