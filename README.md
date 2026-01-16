# PyTorch独立模型仓库

本仓库用于存储从transformers等代码仓中抽离出来的独立PyTorch模型，这些模型可以在不依赖原代码仓的情况下运行，仅需要安装PyTorch和少量必要的第三方库。

## 仓库目的

- **解耦依赖**：将模型代码从大型框架中解耦，减少依赖和复杂性
- **独立运行**：模型可以在仅安装PyTorch的环境中运行
- **简化部署**：便于在生产环境中部署和使用
- **学习研究**：便于深入研究模型内部实现细节
- **定制开发**：方便对模型进行定制和修改

## 已有模型

### 1. GLM4V
- 目录：`models/glm4v/`
- 类型：多模态视觉语言模型
- 特性：支持图像和文本输入，适用于视觉问答、图像描述等任务

### 2. Qwen3-VL-MOE
- 目录：`models/qwen3_vl_moe_standalone/`
- 类型：多模态视觉语言混合专家模型
- 特性：采用MOE架构，结合视觉和语言能力

## 如何使用

### 环境要求

- Python 3.8+
- PyTorch 1.13+
- NumPy (部分模型可能需要)

### 安装依赖

```bash
pip install torch numpy
```

### 运行测试

```bash
# 测试单个模型
python test_glm4v.py
python test_qwen3_vl_moe.py

# 测试所有模型
python test_all_models.py
```

### 基本使用示例

```python
# GLM4V示例
from models.glm4v import Glm4vForConditionalGeneration, Glm4vConfig

# 初始化配置
config = Glm4vConfig(
    text_config={
        "vocab_size": 10000,
        "hidden_size": 768,
        "num_attention_heads": 8,
        "num_hidden_layers": 4
    },
    vision_config={
        "hidden_size": 768,
        "image_size": 224,
        "patch_size": 16
    }
)

# 创建模型
model = Glm4vForConditionalGeneration(config)

# Qwen3-VL-MOE示例
from models.qwen3_vl_moe_standalone import Qwen3VLMoeForConditionalGeneration, Qwen3VLMoeConfig

# 初始化配置
config = Qwen3VLMoeConfig(
    text_config={
        "vocab_size": 10000,
        "hidden_size": 1024,
        "num_attention_heads": 8,
        "num_hidden_layers": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2
    },
    vision_config={
        "hidden_size": 576,
        "out_hidden_size": 1024
    }
)

# 创建模型
model = Qwen3VLMoeForConditionalGeneration(config)
```

## 抽离模型的步骤

### 1. 分析依赖

- 查看模型文件中的导入语句
- 识别依赖的外部库和模块
- 确定需要保留的代码部分

### 2. 创建独立目录

```bash
mkdir -p models/your_model_name
```

### 3. 复制核心代码

- 复制模型的主要实现文件
- 复制依赖的配置文件和工具类
- 移除对原框架的依赖

### 4. 实现必要的工具类

- 实现简化版的配置类（如PreTrainedConfig）
- 实现必要的工具函数
- 实现缓存和模型输出类

### 5. 修改导入语句

- 将原框架的导入替换为本地导入
- 移除不必要的依赖

### 6. 创建测试脚本

- 创建简单的测试脚本验证模型功能
- 测试配置初始化和模型初始化
- 测试前向传播功能

### 7. 验证独立运行

```bash
cd models/your_model_name
python example.py
```

## 最佳实践

### 1. 保持代码简洁

- 只保留必要的代码部分
- 移除原框架中不必要的功能
- 简化配置和参数

### 2. 确保兼容性

- 使用标准的PyTorch API
- 避免使用框架特定的功能
- 保持模型接口的一致性

### 3. 提供清晰的文档

- 为每个模型提供README
- 说明模型的功能和用途
- 提供使用示例和测试脚本

### 4. 测试覆盖

- 测试模型的基本功能
- 测试不同的输入场景
- 测试模型在不同设备上的运行

### 5. 版本管理

- 记录模型的来源和版本
- 记录依赖的PyTorch版本
- 保持代码的可追溯性

## 常见问题

### 1. 模型加载失败

- 检查PyTorch版本是否兼容
- 检查依赖库是否正确安装
- 检查模型配置是否正确

### 2. 性能问题

- 确保模型在GPU上运行（如果可用）
- 检查输入数据的大小和批次
- 考虑使用半精度（FP16）计算

### 3. 内存不足

- 减小批次大小
- 减小模型尺寸
- 使用梯度检查点（如果支持）

## 贡献指南

如果您想贡献新的独立模型或改进现有模型，请遵循以下步骤：

1. Fork本仓库
2. 创建您的分支
3. 实现新模型或改进
4. 添加测试脚本
5. 提交拉取请求

## 许可证

本仓库中的模型代码遵循原模型的许可证。请查看每个模型目录中的许可证文件。

## 联系方式

如有问题或建议，请通过以下方式联系：

- 邮箱：your.email@example.com
- GitHub Issues：提交问题到仓库的Issues页面

---

**注意**：本仓库中的模型代码主要用于学习和研究目的。在生产环境中使用前，请确保您理解模型的功能和限制，并遵循相关的许可证要求。