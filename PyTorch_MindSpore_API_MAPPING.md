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
import torch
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
import mindspore
import mindspore.nn as ms_nn

class MyModel(ms_nn.Cell):
    def __init__(self):
        super().__init__()
        self.layers = ms_nn.CellList([
            ms_nn.Dense(128, 256),
            ms_nn.Dense(256, 512)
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
| `nn.Linear(in_features, out_features, bias=True)` | `mint.nn.Linear(in_features, out_features, bias=True)` | 全连接层 |
| `nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` | `mint.nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)` | 2D卷积层 |
| `nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)` | `mint.nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding)` | 3D卷积层 |
| `nn.LayerNorm(normalized_shape, eps, elementwise_affine)` | `mint.nn.LayerNorm(normalized_shape, eps, elementwise_affine)` | 层归一化 |
| `nn.Embedding(num_embeddings, embedding_dim)` | `mint.nn.Embedding(num_embeddings, embedding_dim)` | 嵌入层 |

### 代码示例

```python
# PyTorch
import torch
import torch.nn as nn

self.query = nn.Linear(hidden_size, num_heads * head_dim, bias=True)
self.key = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=True)
self.value = nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=True)
self.output = nn.Linear(num_heads * head_dim, hidden_size, bias=False)

# MindSpore
import mindspore
import mindspore.mint as mint

self.query = mint.nn.Linear(hidden_size, num_heads * head_dim, bias=True)
self.key = mint.nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=True)
self.value = mint.nn.Linear(hidden_size, num_key_value_heads * head_dim, bias=True)
self.output = mint.nn.Linear(num_heads * head_dim, hidden_size, bias=False)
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
| `torch.repeat_interleave(input, repeats, dim)` | `mint.repeat_interleave(input, repeats, axis)` | 重复拼接 |

### 代码示例

```python
# PyTorch
import torch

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
import mindspore.mint as mint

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
import torch
import torch.nn as nn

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
import mindspore
from mindspore import initializer as init

def post_init(self):
    for name, module in self.cells_and_names():
        if isinstance(module, mindspore.nn.Dense):
            init.normal_(module.weight, mean=0.0, std=0.02)
            if module.has_bias:
                init.zeros_(module.bias)
        elif isinstance(module, mindspore.nn.LayerNorm):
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
| `torch.nn.functional.silu(input)` | `mint.silu(input)` | SiLU 激活 |
| 自定义 GELU | `mint.tanh` 组合 | GELU 激活 |

### 代码示例

```python
# PyTorch 激活函数
import torch
import torch.nn.functional as F

def gelu(x):
    return 0.5 * x * (1.0 + torch.tanh(torch.sqrt(2.0 / torch.pi) * (x + 0.044715 * torch.pow(x, 3.0))))

def silu(x):
    return x * torch.sigmoid(x)

ACT2FN = {
    "gelu": gelu,
    "relu": torch.relu,
    "silu": silu,
    "selu": F.selu,
}

# MindSpore 激活函数
import mindspore.mint as mint

def gelu(x):
    return 0.5 * x * (1.0 + mint.tanh(mint.sqrt(mindspore.Tensor(2.0 / mindspore.pi, dtype=x.dtype)) * (x + 0.044715 * mint.pow(x, 3.0))))

def silu(x):
    return x * mint.sigmoid(x)

ACT2FN = {
    "gelu": gelu,
    "relu": mint.relu,
    "silu": silu,
    "selu": mint.silu,
}
```

---

## 6. 注意力机制映射

### 规则描述
注意力机制是 Transformer 模型的核心，其实现中的 API 映射需要特别注意参数名。

### 映射案例

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `F.softmax(input, dim, dtype)` | `mint.softmax(input, axis, dtype)` | Softmax 操作 |
| `F.dropout(input, p, training)` | `mint.dropout(input, p, training)` | Dropout 操作 |
| `F.cross_entropy(input, target)` | `F.cross_entropy(input, target)` | 交叉熵损失 |
| `F.grid_sample(input, grid, mode, align_corners)` | `mint.nn.functional.grid_sample(input, grid, mode, align_corners)` | 网格采样 |

### 代码示例

```python
# PyTorch 注意力
import torch
import torch.nn.functional as F

def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout):
    attn_weights = torch.matmul(query, key.transpose(-2, -1))
    
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    
    attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32)
    attn_weights = F.dropout(attn_weights, p=dropout, training=module.training)
    
    attn_output = torch.matmul(attn_weights, value)
    return attn_output, attn_weights

# MindSpore 注意力
import mindspore
import mindspore.mint as mint
import mindspore.nn.functional as F

def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout):
    attn_weights = mint.matmul(query, key.transpose(-2, -1))
    
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask
    
    attn_weights = mint.softmax(attn_weights, axis=-1, dtype=mindspore.float32)
    attn_weights = mint.dropout(attn_weights, p=dropout, training=module.training)
    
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
import torch

def create_causal_mask(config, input_embeds, attention_mask):
    batch_size, seq_len, _ = input_embeds.shape
    causal_mask = torch.triu(torch.full((seq_len, seq_len), -float("inf")), diagonal=1)
    causal_mask = causal_mask.unsqueeze(0).unsqueeze(0)
    return causal_mask

# MindSpore 因果掩码
import mindspore.mint as mint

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
import torch
torch.cat([tensor1, tensor2], dim=0)
torch.sum(tensor, dim=-1)

# MindSpore
import mindspore.mint as mint
mint.cat([tensor1, tensor2], axis=0)
mint.sum(tensor, axis=-1)
```

### 8.2 方法名差异

部分方法名有细微差异：

```python
# PyTorch 方法
import torch
tensor.repeat_interleave(2, dim=-1)
tensor.contiguous()

# MindSpore 方法
import mindspore.mint as mint
tensor.repeat_interleave(2, axis=-1)
tensor.contiguous()
```

### 8.3 参数名称差异

| PyTorch | MindSpore |
|---------|-----------|
| `bias=True/False` | `has_bias=True/False` |
| `dtype=torch.float32` | `dtype=mindspore.float32` |
| `device=torch.device('cuda')` | `device=device` |
| `nn.Linear` | `ms_nn.Dense` |

### 8.4 函数名差异

| PyTorch | MindSpore |
|---------|-----------|
| `torch.jit.trace()` | `mindspore.jit()` |
| `torch.nn.functional.grid_sample()` | `mindspore.nn.functional.grid_sample()` |

### 8.5 命名空间选择

MindSpore 提供两种 API 风格，但推荐使用 `mint` 高层接口：

```python
# 推荐：使用 mint 高层接口（更接近 PyTorch）
import mindspore.mint as mint
mint.cat([t1, t2], axis=0)
mint.matmul(a, b)
mint.softmax(x, axis=-1)
mint.dropout(x, p=0.1)

# 备选：使用 nn 接口
import mindspore.nn as ms_nn
ms_nn.Dense(in_features, out_features)
ms_nn.LayerNorm(normalized_shape)
ms_nn.ReLU()

# 说明：mint 接口更简洁，nn 接口功能更丰富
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
| Dropout | `F.dropout(x, p, training)` | `mint.dropout(x, p, training)` |
| 层归一化 | `nn.LayerNorm()` | `ms_nn.LayerNorm()` |
| 全连接 | `nn.Linear()` | `ms_nn.Dense()` |

---

## 最小修改迁移策略

为了尽量减少代码修改，建议采用以下策略：

### 策略一：直接替换法（推荐）

只需修改 import 语句，保持代码结构不变：

```python
# PyTorch
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 256, bias=True)
    
    def forward(self, x):
        return self.linear(x)

# MindSpore（只需修改 import）
import mindspore
import mindspore.mint as mint

class Model(mint.nn.Cell):
    def __init__(self):
        super().__init__()
        self.linear = mint.nn.Linear(128, 256, bias=True)
    
    def construct(self, x):
        return self.linear(x)
```

**注意**：
- 继承类：`nn.Module` → `mint.nn.Cell`
- 网络层：`nn.Linear` → `mint.nn.Linear`
- 参数：`bias` 参数保持不变！

### 策略二：创建兼容适配层（零修改）

创建一个适配模块，让 PyTorch 代码几乎不需要修改：

```python
# migrate_adapter.py
import mindspore.mint as mint
import mindspore.nn as ms_nn

class nn:
    """PyTorch nn 模块适配器"""
    
    @staticmethod
    def Linear(in_features, out_features, bias=True):
        return mint.nn.Linear(in_features, out_features, bias=bias)
    
    @staticmethod
    def LayerNorm(normalized_shape, eps=1e-5, elementwise_affine=True):
        return mint.nn.LayerNorm(normalized_shape, eps=eps)
    
    @staticmethod
    def Embedding(num_embeddings, embedding_dim, padding_idx=None):
        return mint.nn.Embedding(num_embeddings, embedding_dim)
    
    @staticmethod
    def Dropout(p=0.5):
        return mint.nn.Dropout(p)
    
    @staticmethod
    def Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        return mint.nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, has_bias=bias)
    
    @staticmethod
    def Conv3d(in_channels, out_channels, kernel_size, stride=1, padding=0, bias=True):
        return mint.nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, has_bias=bias)

class torch:
    """PyTorch torch 模块适配器"""
    
    cat = mint.cat
    stack = mint.stack
    matmul = mint.matmul
    softmax = mint.softmax
    dropout = mint.dropout
    arange = mint.arange
    ones = mint.ones
    zeros = mint.zeros
    rand = mint.rand
    randn = mint.randn
    empty = mint.empty
    sum = mint.sum
    mean = mint.mean
    abs = mint.abs
    clamp = mint.clamp
    argmax = mint.argmax
    argmin = mint.argmin
    topk = mint.topk
    sort = mint.sort
    unsqueeze = mint.unsqueeze
    squeeze = mint.squeeze
    expand = mint.expand
    reshape = mint.reshape
    view = mint.reshape
    transpose = mint.transpose
    permute = mint.permute
    repeat = mint.repeat
    repeat_interleave = mint.repeat_interleave
    gather = mint.gather
    index_select = mint.index_select
    masked_fill = mint.masked_fill
    where = mint.where
    chunk = mint.chunk
    split = mint.split
    stack = mint.stack
    concat = mint.cat
    mul = mint.mul
    add = mint.add
    sub = mint.sub
    div = mint.div
    floor_divide = mint.floor_divide
    exp = mint.exp
    log = mint.log
    sqrt = mint.sqrt
    rsqrt = mint.rsqrt
    pow = mint.pow
    neg = mint.neg
    sin = mint.sin
    cos = mint.cos
    tanh = mint.tanh
    gelu = mint.gelu
    relu = mint.relu
    silu = mint.silu
    sigmoid = mint.sigmoid
    log_softmax = mint.log_softmax
    dropout = mint.dropout
    layer_norm = mint.layer_norm
    rms_norm = mint.rms_norm

# 使用方式（代码几乎不需要修改）
from migrate_adapter import torch, nn

class Model(nn.Module):  # 注意：这里 nn.Module 需要改为 nn.Cell
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(128, 256, bias=True)
    
    def forward(self, x):
        x = torch.cat([x, x], dim=0)  # dim 需要改为 axis
        return self.linear(x)
```

### 策略三：宏替换方案（最简修改）

使用宏定义批量替换：

```python
# 在文件开头添加
import mindspore.mint as mint
import mindspore.nn as ms_nn

# 使用宏替换
def replace_pyorch_to_mindspore(code):
    replacements = {
        'nn.Linear': 'ms_nn.Dense',
        'bias=True': 'has_bias=True',
        'bias=False': 'has_bias=False',
        '.dim=': '.axis=',
        'torch.': 'mint.',
        'torch': 'mint',
    }
    for old, new in replacements.items():
        code = code.replace(old, new)
    return code
```

---

## 注意事项

### 关键参数差异

| 功能 | PyTorch | MindSpore | 修改建议 |
|------|---------|-----------|----------|
| 全连接层 | `nn.Linear(in, out, bias)` | `mint.nn.Linear(in, out, bias)` | **无需修改** |
| 维度参数 | `dim=0` | `axis=0` | dim → axis |
| 归一化层 | `LayerNorm(shape)` | `mint.nn.LayerNorm(shape)` | **无需修改** |
| Dropout | `F.dropout(x, p)` | `mint.nn.Dropout(p)` | 修改导入 |
| 卷积层 | `nn.Conv2d(...)` | `mint.nn.Conv2d(...)` | **无需修改** |

### 代码修改清单

将以下内容批量替换：

1. `import torch` → `import mindspore.mint as mint`
2. `nn.Module` → `mint.nn.Cell`
3. `torch.xxx` → `mint.xxx`
4. `torch` → `mint`
5. `.dim=` → `.axis=`

**重要**：`bias` 参数保持不变，无需修改！

### 迁移原则

1. **模块基类**：`nn.Module` → `mint.nn.Cell`
2. **神经网络层**：`nn.*` → `mint.nn.*`（参数保持不变）
3. **张量操作**：`torch.*` → `mint.*`，维度参数 `dim` → `axis`
4. **Functional 函数**：`F.*` → `mint.*`
5. **代码结构**：基本保持一致，便于迁移和维护

**最小修改技巧**：
- 使用 `import mindspore.mint as mint` 保持代码结构
- 仅修改维度参数（`dim` → `axis`）
- 利用适配器模式减少大规模代码改动

建议在迁移过程中保持代码结构不变，仅替换 API 调用，这样可以最大限度地减少改动并降低出错风险。
