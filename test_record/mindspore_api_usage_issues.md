# MindSpore API 使用不规范问题汇总

**检查日期**: 2026-03-23  
**检查范围**: models/*/mindspore_code/  
**总模型数**: 约 50+ 个已转换模型

---

## 一、问题分类汇总

### 类型1: 激活函数使用错误

#### 1.1 `mint.gelu` 应为 `mint.nn.functional.gelu`

| 模型 | 文件位置 | 当前代码 | 应改为 |
|------|---------|---------|--------|
| **llama** | `utils.py` | `"gelu": mint.gelu` | `"gelu": mint.nn.functional.gelu` |

**说明**: `mint.gelu` 不存在，应该使用 `mint.nn.functional.gelu`

---

### 类型2: 未导入 mint，直接使用 nn 接口

以下模型在 MindSpore 代码中没有导入 `mint`，直接使用了 `mindspore.nn` 接口：

| 序号 | 模型 | 导入语句 | 影响 |
|------|------|---------|------|
| 1 | **align** | `from mindspore import nn` | 使用 `nn.Embedding`, `nn.LayerNorm` 等 |
| 2 | **bamba** | `from mindspore import nn, ops` | 严重，无 mint 导入 |
| 3 | **bark** | `from mindspore import nn, ops` | 严重，无 mint 导入 |
| 4 | **bart** | `from mindspore import nn, Parameter` | 使用 `nn.Embedding`, `nn.LayerNorm` |
| 5 | **blt** | `from mindspore import nn` | 严重，无 mint 导入 |
| 6 | **gpt2** | `from mindspore import nn` | 严重，无 mint 导入 |
| 7 | **t5** | `from mindspore import nn` | 严重，无 mint 导入 |

**影响**: 这些模型直接使用了 MindSpore 原生 nn 接口，而非 PyTorch 兼容的 mint 接口

---

### 类型3: 混合使用 nn 和 mint，但未统一

以下模型虽然导入了 mint，但仍然混用 nn 接口：

| 模型 | 问题接口 | 出现位置 |
|------|---------|---------|
| **audioflamingo3** | `nn.Conv1d`, `nn.AvgPool1d`, `ms_ops.*` | modeling_audioflamingo3.py |
| **aya_vision** | `nn.CrossEntropyLoss()` | modeling_aya_vision.py |
| **bamba** | `nn.Conv1d`, `nn.Embedding` | modeling_bamba.py |
| **bark** | `nn.LayerNorm`, `nn.Embedding` | modeling_bark.py |
| **beit** | `nn.SequentialCell` | modeling_beit.py |
| **blenderbot** | `nn.LayerNorm`, `nn.Embedding` | modeling_blenderbot.py |
| **bloom** | `nn.Embedding`, `nn.LayerNorm` | modeling_bloom.py |
| **bridgetower** | `nn.MultiheadAttention`, `nn.Conv2d`, `nn.Embedding` | modeling_bridgetower.py |

---

### 类型4: 使用 `ops` 模块而非 `mint`

以下模型直接使用了 `mindspore.ops` 而非 `mint` 中的对应操作：

| 模型 | 导入方式 | 使用的 ops 操作 |
|------|---------|----------------|
| **audioflamingo3** | `from mindspore import ops as ms_ops` | `ms_ops.transpose`, `ms_ops.dropout`, `ms_ops.gelu` |
| **autoformer** | `from mindspore import ops` | 分布相关操作 |
| **blip_2** | `import mindspore.ops as ops` | `mint.ops.interpolate`, `ops.ReduceAll` |
| **bridgetower** | `from mindspore import ops` | `ops.stop_gradient` |
| **camembert** | `from mindspore import ops` | 各种操作 |
| **canine** | `from mindspore import ops` | 单独导入 ops |
| **chinese_clip** | `import mindspore.ops as ops` | `ops.matmul`, `ops.ExpandDims` |
| **clap** | `import mindspore.ops as ops` | ops 操作 |
| **clip** | `import mindspore.ops as ops` | ops 操作 |
| **clipseg** | `import mindspore.ops as ops` | ops 操作 |
| **clvp** | `import mindspore.ops as ops` | ops 操作 |
| **codegen** | `import mindspore.ops as ops` | ops 操作 |
| **cohere** | `import mindspore.ops as ops` | ops 操作 |
| **cohere2** | `import mindspore.ops as ops` | ops 操作 |
| **convnext** | `import mindspore.ops as ops` | ops 操作 |
| **deberta** | `import mindspore.ops as ops` | ops 操作 |
| **detr** | `import mindspore.ops as ops` | ops 操作 |

---

### 类型5: Dropout 参数未正确处理

| 模型 | 问题 | 当前代码 | 应改为 |
|------|------|---------|--------|
| **chinese_clip** | `nn.Dropout(0.0)` 非法 | `nn.Dropout(config.hidden_dropout_prob)` | `mint.nn.Dropout(1.0 - prob)` |
| **clap** | `nn.Dropout(0.0)` 非法 | `nn.Dropout(config.hidden_dropout_prob)` | `mint.nn.Dropout(1.0 - prob)` |
| **clipseg** | `nn.Dropout(0.0)` 非法 | `nn.Dropout(p=config.hidden_dropout_prob)` | `mint.nn.Dropout(1.0 - prob)` |
| **codegen** | `nn.Dropout(0.0)` 非法 | `nn.Dropout(config.embd_pdrop)` | `mint.nn.Dropout(1.0 - prob)` |

**说明**: MindSpore 的 `nn.Dropout(keep_prob)` 要求 `keep_prob ∈ (0, 1]`，当 `prob=0.0` 时 `keep_prob=1.0` 是合法的，但某些实现直接传了 0.0

---

## 二、问题严重程度分级

### 🔴 严重（需立即修复）
1. **未导入 mint 的模型**（7个）: align, bamba, bark, bart, blt, gpt2, t5
2. **激活函数错误**（1个）: llama (mint.gelu)
3. **Dropout 参数错误**（4个）: chinese_clip, clap, clipseg, codegen

### 🟡 中等（建议修复）
4. **混用 ops 和 mint**（17个）: 所有使用 `import mindspore.ops as ops` 的模型
5. **混用 nn 和 mint**（8个）: audioflamingo3, aya_vision, bamba, bark, beit, blenderbot, bloom, bridgetower

### 🟢 轻微（可选修复）
6. 其他不规范的导入方式

---

## 三、正确用法示例

### 1. 导入语句规范
```python
# 正确 - 同时导入 nn 和 mint
from mindspore import nn, mint

# 错误 - 只导入 nn，会导致使用 nn.Embedding 等非 mint 接口
from mindspore import nn
```

### 2. 层接口规范
```python
# 正确 - 使用 mint.nn
self.dropout = mint.nn.Dropout(p=0.1)  # p 是丢弃概率
self.linear = mint.nn.Linear(in_features, out_features)
self.embedding = mint.nn.Embedding(num_embeddings, embedding_dim)

# 错误 - 使用原生 nn
self.dropout = nn.Dropout(keep_prob=0.9)  # 参数含义不同！
self.linear = nn.Dense(in_features, out_features)
self.embedding = nn.Embedding(num_embeddings, embedding_dim)
```

### 3. 激活函数规范
```python
# 正确
x = mint.nn.functional.gelu(x)
x = mint.nn.functional.relu(x)
x = mint.nn.functional.softmax(x, dim=-1)

# 错误
x = mint.gelu(x)  # mint.gelu 不存在
x = ops.gelu(x)   # 应该使用 mint
```

### 4. 张量操作规范
```python
# 正确
x = mint.matmul(a, b)
x = mint.transpose(x, (0, 2, 1))
x = mint.reshape(x, (batch_size, -1))

# 错误
x = ops.matmul(a, b)  # 应使用 mint
x = ms_ops.transpose(x, (0, 2, 1))  # 不应使用别名
```

### 5. Dropout 参数转换
```python
# PyTorch 风格配置（概率表示丢弃比例）
dropout_prob = config.hidden_dropout_prob  # 如 0.1 表示10%丢弃

# 转换为 MindSpore（概率表示保留比例）
keep_prob = 1.0 - dropout_prob
if keep_prob <= 0:
    keep_prob = 1.0  # 不丢弃

# 使用 mint.nn.Dropout（注意参数名是 p 而非 keep_prob）
self.dropout = mint.nn.Dropout(p=dropout_prob)  # mint.nn.Dropout 接受 p
```

---

## 四、修复建议

### 优先级1：修复导入问题（7个模型）
```bash
# 修复模板：在 modeling_*.py 和 utils.py 中添加 mint 导入
sed -i 's/from mindspore import nn$/from mindspore import nn, mint/g' models/*/mindspore_code/*.py
```

### 优先级2：修复激活函数（1个模型）
```python
# llama/utils.py
# 修改 "gelu": mint.gelu -> "gelu": mint.nn.functional.gelu
```

### 优先级3：修复 Dropout（4个模型）
```python
# 修改所有 nn.Dropout -> mint.nn.Dropout
# 确保参数传递正确（p 而非 keep_prob）
```

### 优先级4：统一使用 mint 而非 ops（17个模型）
```python
# 将 ops.matmul -> mint.matmul
# 将 ops.transpose -> mint.transpose
# ...
```

---

## 五、统计

| 问题类型 | 模型数量 | 修复优先级 |
|---------|---------|-----------|
| 未导入 mint | 7 | 🔴 高 |
| 激活函数错误 | 1 | 🔴 高 |
| Dropout 参数错误 | 4 | 🔴 高 |
| 混用 nn 接口 | 8 | 🟡 中 |
| 使用 ops 而非 mint | 17 | 🟡 中 |
| **总计** | **37** | |

**注**: 共检查约 50+ 个模型，37 个存在不同程度的不规范问题
