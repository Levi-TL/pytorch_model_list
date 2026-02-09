此为映射规则的初始版本，后续会根据实际项目转换经验不断更新。

# PyTorch 与 MindSpore API 映射规则指南

本文档总结了 PyTorch 代码迁移到 MindSpore 时的主要 API 映射规则，基于实际项目转换经验整理。

## 目录

- [1. 模块基类映射](#1-模块基类映射)
- [2. 神经网络层映射](#2-神经网络层映射)
- [3. 张量操作映射](#3-张量操作映射)
- [4. 初始化函数映射](#4-初始化函数映射)
- [5. 激活函数映射](#5-激活函数映射)
- [6. 注意力机制映射](#6-注意力机制映射)
- [7. 工具函数映射](#7-工具函数映射)
- [8. 重要注意事项](#8-重要注意事项)

---

## 1. 模块基类映射

### 规则描述
PyTorch 和 MindSpore 都采用面向对象的神经网络模块设计，但基类名称不同。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.nn.Module` | `mindspore.nn.Cell` | 神经网络模块基类 |
| `torch.nn.ModuleList` | `mindspore.nn.CellList` | 模块列表容器 |
| `torch.nn.Sequential` | `mindspore.nn.SequentialCell` | 顺序容器 |

### 代码示例

```python
# PyTorch
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(128, 256),
            nn.Linear(256, 512)
        ])
    
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

# MindSpore
import mindspore.nn as ms_nn
import mindspore.mint.nn as mint_nn

class MyModel(ms_nn.Cell):
    def __init__(self):
        super().__init__()
        self.layers = ms_nn.CellList([
            mint_nn.Linear(128, 256),
            mint_nn.Linear(256, 512)
        ])
    
    def construct(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
```

---

## 2. 神经网络层映射

### 规则描述
常见的神经网络层在两个框架中功能相同，但命名和参数略有差异。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.nn.Linear(in_features, out_features, bias=True)` | `mindspore.mint.nn.Linear(in_features, out_features, has_bias=True)` | 全连接层 |
| `torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` | `mindspore.mint.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` | 2D卷积层 |
| `torch.nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)` | `mindspore.mint.nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)` | 3D卷积层 |
| `torch.nn.LayerNorm(normalized_shape, eps, elementwise_affine)` | `mindspore.mint.nn.LayerNorm(normalized_shape, eps, elementwise_affine)` | 层归一化 |
| `torch.nn.Embedding(num_embeddings, embedding_dim)` | `mindspore.mint.nn.Embedding(num_embeddings, embedding_dim)` | 嵌入层 |

### 代码示例

```python
# PyTorch
self.query = nn.Linear(hidden_size, num_heads * head_dim, bias=True)
self.key = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=True)
self.value = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=True)
self.output = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

# MindSpore
import mindspore.mint.nn as mint_nn

self.query = mint_nn.Linear(hidden_size, num_heads * head_dim, has_bias=True)
self.key = mint_nn.Linear(hidden_size, num_key_value_heads * head_dim, has_bias=True)
self.value = mint_nn.Linear(hidden_size, num_key_value_heads * head_dim, has_bias=True)
self.output = mint_nn.Linear(num_heads * head_dim, hidden_size, has_bias=False)
```

---

## 3. 张量操作映射

### 规则描述
张量操作是最常用的 API，MindSpore 提供了 `mindspore.mint` 高层接口来对应 PyTorch 的 `torch` 接口。

### 映射案例

| PyTorch | MindSpore (mint) | 说明 |
|---------|------------------|------|
| `torch.cat(tensors, dim)` | `mint.cat(tensors, axis)` | 张量拼接 |
| `torch.stack(tensors, dim)` | `mint.stack(tensors, axis)` | 张量堆叠 |
| `torch.split(tensor, split_size_or_sections, dim)` | `mint.split(tensor, split_size, axis)` | 张量分割 |
| `torch.matmul(tensor1, tensor2)` | `mint.matmul(tensor1, tensor2)` | 矩阵乘法 |
| `torch.softmax(input, dim)` | `mint.softmax(input, axis)` | Softmax 运算 |
| `torch.dropout(input, p, training)` | `mint.dropout(input, p, training)` | Dropout |
| `torch.arange(start, end, step)` | `mint.arange(start, end, step)` | 生成序列 |
| `torch.ones(*size)` | `mint.ones(*size)` | 全1张量 |
| `torch.zeros(*size)` | `mint.zeros(*size)` | 全0张量 |
| `torch.empty(*size)` | `mint.empty(*size)` | 未初始化张量 |
| `torch.triu(input, diagonal)` | `mint.triu(input, diagonal)` | 上三角矩阵 |
| `torch.diagonal(input, offset, dim1, dim2)` | `mint.diagonal(input, offset, dim1, dim2)` | 对角线元素 |
| `torch.rsqrt(input)` | `mint.rsqrt(input)` | 平方根倒数 |
| `torch.full(size, fill_value)` | `mint.full(size, fill_value)` | 填充张量 |
| `torch.repeat_interleave(input, repeats, dim)` | `mint.repeat_interleave(input, repeats, dim)` | 重复拼接 |

### 代码示例

```python
# PyTorch
def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = torch.cat([m[i % 3] for i, m in enumerate(torch.split(cos, mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    sin = torch.cat([m[i % 3] for i, m in enumerate(torch.split(sin, mrope_section, dim=-1))], dim=-1).unsqueeze(unsqueeze_dim)
    
    cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, dim=-1)
    sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, dim=-1)
    
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed

# MindSpore
def apply_multimodal_rotary_pos_emb(q, k, cos, sin, mrope_section, unsqueeze_dim=1):
    mrope_section = mrope_section * 2
    cos = mint.cat([m[i % 3] for i, m in enumerate(mint.split(cos, mrope_section, axis=-1))], axis=-1).unsqueeze(unsqueeze_dim)
    sin = mint.cat([m[i % 3] for i, m in enumerate(mint.split(sin, mrope_section, axis=-1))], axis=-1).unsqueeze(unsqueeze_dim)
    
    cos = cos[..., : cos.shape[-1] // 2].repeat_interleave(2, axis=-1)
    sin = sin[..., : sin.shape[-1] // 2].repeat_interleave(2, axis=-1)
    
    q_embed = mint.cat([q_embed, q_pass], axis=-1)
    k_embed = mint.cat([k_embed, k_pass], axis=-1)
    return q_embed, k_embed
```

---

## 4. 初始化函数映射

### 规则描述
权重初始化函数用于神经网络参数的随机初始化。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `nn.init.normal_(tensor, mean=0.0, std=0.02)` | `init.normal_(tensor, mean=0.0, std=0.02)` | 正态分布初始化 |
| `nn.init.zeros_(tensor)` | `init.zeros_(tensor)` | 零初始化 |
| `nn.init.ones_(tensor)` | `init.ones_(tensor)` | 壹初始化 |

### 代码示例

```python
# PyTorch
def post_init(self):
    for name, module in self.named_modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                nn.init.zeros_(module.bias)

# MindSpore
import mindspore.nn.functional as mint_nn_f

def post_init(self):
    for name, module in self.cells_and_names():
        if isinstance(module, mint_nn.Linear):
            init.normal_(module.weight, mean=0.0, std=0.02)
            if module.has_bias:
                init.zeros_(module.bias)
        elif isinstance(module, LayerNorm):
            init.ones_(module.weight)
            if hasattr(module, "bias") and module.bias is not None:
                init.zeros_(module.bias)
```

---

## 5. 激活函数映射

### 规则描述
激活函数的映射相对直接，但需要注意函数名称可能不同。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.relu(input)` | `mint.relu(input)` | ReLU 激活 |
| `torch.sigmoid(input)` | `mint.sigmoid(input)` | Sigmoid 激活 |
| `torch.tanh(input)` | `mint.tanh(input)` | Tanh 激活 |
| `torch.nn.functional.selu(input)` | `mindspore.nn.functional.selu(input)` | SELU 激活 |
| 自定义 GELU | `mint.tanh` 组合 | GELU 激活 |

### 代码示例

```python
# PyTorch 激活函数
def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

def silu(x):
    return x * torch.sigmoid(x)

ACT2FN = {
    "gelu": gelu,
    "relu": torch.nn.functional.relu,
    "silu": silu,
    "selu": torch.nn.functional.selu,
}

# MindSpore 激活函数
import mindspore.nn.functional as mint_nn_f

def gelu(x):
    return 0.5 * x * (1.0 + mint.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * mint.pow(x, 3.0))))

def silu(x):
    return x * mint.sigmoid(x)

ACT2FN = {
    "gelu": gelu,
    "relu": mint.relu,
    "silu": silu,
    "selu": mint_nn_f.selu,
}
```

---

## 6. 注意力机制映射

### 规则描述
注意力机制是 Transformer 模型的核心，其实现中的 API 映射需要特别注意参数名。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.nn.functional.softmax(input, dim)` | `mindspore.nn.functional.softmax(input, axis)` | Softmax 操作 |
| `torch.nn.functional.dropout(input, p, training)` | `mindspore.nn.functional.dropout(input, p, training)` | Dropout 操作 |
| `torch.nn.functional.cross_entropy(input, target)` | `mindspore.nn.functional.cross_entropy(input, target)` | 交叉熵损失 |
| `torch.nn.functional.grid_sample(input, grid, mode, align_corners)` | `mindspore.nn.functional.grid_sample(input, grid, mode, align_corners)` | 网格采样 |

### 代码示例

```python
# PyTorch 注意力
def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout):
    attn_weights = torch.matmul(query, key.transpose(-2, -1))
    
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    
    attn_weights = torch.nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights

# MindSpore 注意力
import mindspore.nn.functional as mint_nn_f

def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout):
    attn_weights = mint.matmul(query, key.transpose(-2, -1))
    
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    
    attn_weights = mint_nn_f.softmax(attn_weights, axis=-1, dtype=mindspore.float32)
    attn_weights = mint_nn_f.dropout(attn_weights, p=dropout, training=module.training)
    
    attn_output = mint.matmul(attn_weights, value)
    return attn_output, attn_weights
```

---

## 7. 工具函数映射

### 规则描述
模型开发中常用的工具函数和辅助功能。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.no_grad()` | `mindspore.no_grad()` | 关闭梯度计算 |
| `torch.cuda.amp.autocast()` | `mindspore.amp.autocast()` | 自动混合精度 |
| `torch.triu(input, diagonal)` | `mint.triu(input, diagonal)` | 上三角掩码 |
| `torch.full((size), fill_value)` | `mint.full((size), fill_value)` | 填充张量 |
| `torch.arange(start, end, step, dtype)` | `mint.arange(start, end, step, dtype)` | 序列生成 |

### 代码示例

```python
# PyTorch 因果掩码
def create_causal_mask(config, input_embeds, attention_mask):
    batch_size, seq_len, _ = input_embeds.shape
    causal_mask = torch.triu(torch.full((seq_len, seq_len), -float("inf")), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    return causal_mask

# MindSpore 因果掩码
def create_causal_mask(config, input_embeds, attention_mask):
    batch_size, seq_len, _ = input_embeds.shape
    causal_mask = mint.triu(mint.full((seq_len, seq_len), -float("inf")), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    return causal_mask
```

---

## 8. 重要注意事项

### 8.1 维度参数差异

PyTorch 使用 `dim`，MindSpore 使用 `axis`：

```python
# PyTorch
torch.cat([tensor1, tensor2], dim=0)
torch.sum(tensor, dim=-1)

# MindSpore
mint.cat([tensor1, tensor2], axis=0)
mint.sum(tensor, axis=-1)
```

### 8.2 方法名差异

部分方法名有细微差异：

```python
# PyTorch 方法
tensor.repeat_interleave(2, dim=-1)
tensor.contiguous()

# MindSpore 方法
tensor.repeat_interleave(2, axis=-1)  # 相同
tensor.contiguous()  # 相同
```

### 8.3 参数名称差异

| PyTorch | MindSpore |
|---------|-----------|
| `bias=True/False` | `has_bias=True/False` |
| `dtype=torch.float32` | `dtype=mindspore.float32` |
| `device=torch.device('cuda')` | `device=device` |

### 8.4 函数名差异

| PyTorch | MindSpore |
|---------|-----------|
| `torch.jit.trace()` | `mindspore.jit()` |
| `torch.nn.functional.grid_sample()` | `mint.grid_sample()` |

### 8.5 命名空间选择

MindSpore 提供两种 API 风格，但推荐使用 `mint` 高层接口：

```python
# 推荐：使用 mint 高层接口（更接近 PyTorch）
import mindspore.mint as mint
mint.cat([t1, t2], axis=0)
mint.matmul(a, b)

# 说明：mint 接口更简洁，ops 接口功能更底层
# 迁移时优先使用 mint 接口以保持代码一致性
```

---

## 快速参考表

### 常用映射速查

| 功能 | PyTorch | MindSpore |
|------|---------|-----------|
| 拼接 | `torch.cat(tensors, dim)` | `mint.cat(tensors, axis)` |
| 堆叠 | `torch.stack(tensors, dim)` | `mint.stack(tensors, axis)` |
| 分割 | `torch.split(t, split, dim)` | `mint.split(t, split, axis)` |
| 矩阵乘 | `torch.matmul(a, b)` | `mint.matmul(a, b)` |
| 排序 | `torch.arange(start, end, step)` | `mint.arange(start, end, step)` |
| 软最大 | `torch.softmax(x, dim)` | `mint.softmax(x, axis)` |
| 全1张量 | `torch.ones(size)` | `mint.ones(size)` |
| 全0张量 | `torch.zeros(size)` | `mint.zeros(size)` |
| 填充 | `torch.full(size, val)` | `mint.full(size, val)` |
| 上三角 | `torch.triu(x, diag)` | `mint.triu(x, diag)` |
| Dropout | `torch.nn.functional.dropout()` | `mindspore.nn.functional.dropout()` |
| 层归一化 | `torch.nn.LayerNorm()` | `mindspore.mint.nn.LayerNorm()` |

---

## 总结

PyTorch 到 MindSpore 的迁移主要遵循以下原则：

1. **模块基类**：`torch.nn.Module` → `mindspore.nn.Cell`
2. **神经网络层**：`torch.nn.Linear` → `mindspore.mint.nn.Linear`，注意 `bias` → `has_bias`
3. **张量操作**：`torch.*` → `mindspore.mint.*`，维度参数 `dim` → `axis`
4. **Functional 函数**：`torch.nn.functional.*` → `mindspore.nn.functional.*`
5. **代码结构**：基本保持一致，便于迁移和维护

建议在迁移过程中保持代码结构不变，仅替换 API 调用，这样可以最大限度地减少改动并降低出错风险。
