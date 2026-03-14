# PyTorch → MindSpore 映射清单（ConvertAgent 补充）

基于 blip_2 mindspore_code 中残留 torch 调用的分析，列出需要**新增**或**修改**的映射规则。

---

## 一、当前 ConvertAgent 已覆盖

| 类别 | 已映射项 |
|------|----------|
| 基类 | nn.Module→nn.Cell |
| 层 | nn.Linear, nn.Dropout, nn.LayerNorm, nn.Embedding, nn.Conv2d |
| 激活 | F.gelu, F.relu, F.sigmoid, F.tanh |
| 张量 | torch.cat, torch.stack, torch.mean, torch.sum, torch.matmul, torch.zeros, torch.ones, torch.randn, torch.arange, torch.tensor |
| 函数式 | F.softmax, F.log_softmax, F.normalize, F.interpolate, F.pad |
| 初始化 | nn.init.normal_, nn.init.xavier_uniform_, nn.init.constant_ |
| 方法 | forward→construct, .view()→.reshape(), .contiguous()→移除 |

---

## 二、需要新增的映射（运行时调用，必须转换）

### 2.1 张量创建 / 类函数

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.zeros_like(x)` | `mint.zeros_like(x)` | 全 0，形状与 x 相同 |
| `torch.zeros_like(x, requires_grad=False)` | `mint.zeros_like(x)` | 移除 requires_grad |
| `torch.ones_like(x)` | `mint.ones(x.shape, dtype=x.dtype)` | mint 无 ones_like，用 ones |
| `torch.full(size, value)` | `mint.full(size, value)` | 填充 |

### 2.2 激活 / 数学函数

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.tanh(x)` | `mint.tanh(x)` | Tanh |
| `torch.pow(x, n)` | `mint.pow(x, n)` | 幂 |
| `torch.sigmoid(x)` | `mint.sigmoid(x)` | Sigmoid |
| `torch.nn.functional.relu(x)` | `mint.relu(x)` | ReLU |
| `torch.nn.functional.selu(x)` | `mint.selu(x)` | SELU |
| `torch.nn.functional.softmax(x, dim=-1, dtype=...)` | `mint.softmax(x, dim=-1, dtype=...)` | Softmax |
| `torch.nn.functional.dropout(x, p, training=...)` | `mint.nn.functional.dropout(x, p, training=...)` | Dropout |

### 2.3 dtype / device 参数

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `dtype=torch.long` | `dtype=mindspore.int32` | 整数类型，MindSpore 常用 int32 |
| `dtype=torch.int64` | `dtype=mindspore.int64` | 64 位整数 |
| `dtype=torch.float32` | `dtype=mindspore.float32` | 32 位浮点 |
| `dtype=torch.float16` | `dtype=mindspore.float16` | 16 位浮点 |
| `device=xxx` | （移除） | MindSpore 由 context 管理设备 |
| `requires_grad=False` | （移除） | MindSpore 无此参数 |

### 2.4 装饰器 / 上下文

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `@torch.no_grad()` | `@mindspore.jit(mode="PIJIT")` 或 移除 | 推理时关闭梯度 |
| `torch.no_grad()` | `mindspore.no_grad()` | 上下文管理器 |
| `torch.cuda.amp.autocast(enabled=...)` | `mindspore.amp.autocast()` | 混合精度 |

### 2.5 初始化

| PyTorch | MindSpore | 说明 |
|---------|-----------|------|
| `torch.nn.init.zeros_` | `mindspore.common.initializer.Zero` | 零初始化 |
| `torch.nn.init.ones_` | `mindspore.common.initializer.One` | 壹初始化 |
| `torch.initializer.Normal` | `mindspore.common.initializer.Normal` | 正态初始化 |

### 2.6 特殊调用（需规则或移除）

| PyTorch | 处理方式 | 说明 |
|---------|----------|------|
| `torch.jit.is_tracing()` | 替换为 `False` | MindSpore 无 JIT tracing，恒为 False |
| `torch.cuda.is_available()` | `True` 或 `mindspore.get_context("device_target") == "GPU"` | 设备检测 |
| `torch.cuda.device_count()` | 移除或 `1` | 多卡检测，可简化 |
| `module.training` | `self.training` 或 `not self.is_train` | Cell 有 training 属性 |

---

## 三、类型注解 / Docstring（可选）

| PyTorch | MindSpore | 处理建议 |
|---------|-----------|----------|
| `torch.Tensor` | `Tensor` 或保留 | 仅注解，不影响运行 |
| `torch.FloatTensor` | `Tensor` 或保留 | 同上 |
| `torch.LongTensor` | `Tensor` 或保留 | 同上 |
| `torch.device` | 移除或 `str` | 同上 |
| `torch.Size` | 保留（docstring） | 文档示例 |

建议：**优先处理运行时调用**，类型注解可后续批量替换。

---

## 四、已实现（ConvertAgent 2025-03 更新）

- ✅ 新增 api_mappings：torch.zeros_like, torch.ones_like, torch.tanh, torch.pow, torch.sigmoid 等
- ✅ dtype 替换：torch.long→mindspore.int32, torch.float32→mindspore.float32 等
- ✅ 移除 device=、requires_grad= 参数
- ✅ 特殊：torch.jit.is_tracing()→False, @torch.no_grad()→移除
- ✅ torch.ones_like(x)→mint.ones(x.shape, dtype=x.dtype)
- ✅ 初始化：torch.nn.init.zeros_/ones_/normal_ → mindspore.common.initializer.*
- ⚠️ 类型注解（torch.FloatTensor 等）仍保留在 docstring 中，不影响运行

---

## 五、ConvertAgent 实现要点

1. **正则顺序**：先替换复杂模式（如 `dtype=torch.long`），再替换简单 `torch.xxx`。
2. **参数移除**：`device=...`、`requires_grad=...` 用正则删除。
3. **特殊替换**：
   - `torch.jit.is_tracing()` → `False`
   - `mint.ones(..., dtype=torch.long, device=xxx)` → `mint.ones(..., dtype=mindspore.int32)` 并去掉 `device=`
4. **utils.py**：确保 utils 也被完整转换，因其来自 decoupling_code 的 PyTorch 版。
