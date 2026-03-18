# 转换规则速查

## ops vs mint 取舍（强制）

| 用途 | 正确 | 勿用 |
|------|------|------|
| 张量操作 | `mint.cat`、`mint.matmul`、`mint.softmax`、`mint.transpose`、`mint.zeros`、`mint.ones` 等 | `ops.cat`、`ops.matmul` 等 |
| 全连接层 | `mint.nn.Linear(in, out, bias=...)` | `nn.Dense`、`has_bias` |
| 损失函数 | `mint.nn.CrossEntropyLoss` | `mindspore.nn.CrossEntropyLoss` |
| masked_scatter | `tensor.masked_scatter(mask, source)` | 自定义 `masked_scatter(target, mask, source)` 函数 |

**说明**：映射文档要求 `torch.*` → `mint.*`，MindSpore 的 `mint` 为 PyTorch 兼容层，语义更一致；`ops` 为原生接口，转换时勿用 `ops` 替代 `mint`。

## 映射核心

| PyTorch | MindSpore |
|---------|-----------|
| nn.Module | nn.Cell |
| def forward | def construct |
| torch.* | mint.* |
| dtype=torch.long | dtype=mindspore.int32 |
| device=xxx | 移除 |
| torch.ones_like(x) | mint.ones(x.shape, dtype=x.dtype) |

## 易错点

| 错误 | 正确 |
|------|------|
| `mint.concat` | `mint.cat` |
| `mint.zeros(1,2,3)` | `mint.zeros((1,2,3))` 需 tuple |
| `tensor.astype(mint.int64)` | `mindspore.int32` 或 `mindspore.int64` |
| `nn.Dense(..., has_bias=...)` | `mint.nn.Linear(..., bias=...)` |

## 一对一映射

- 类数、方法数：与 decoupling_code 相同
- 行数：mindspore ≥ decoupling × 85%
- 不删 docstring、不合并类/方法、不精简分支
