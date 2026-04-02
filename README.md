# 差分测试系统

本仓库提供了一套基于 Skills 的自动化测试系统，能够将 PyTorch + GPU的原生模型转换为PyTorch + Ascend 以及MindSpore+Ascend模型，并通过对比测试识别PTA(PyTorch+Ascend)和MindSpore的bug。

## 🎯 核心功能

- **代码解耦 Skill**：从 transformers/diffusers 等库中提取独立的 PyTorch 模型代码
- **转换到PTA Skill**：将 PyTorch 代码自动转换到PyTorch+Ascend上 --待规划
- **AI框架转换 Skill**：将 PyTorch 代码自动转换为 MindSpore 代码
- **测试生成 Skill**：自动生成 PyTorch、MindSpore 和一致性对比测试用例
- **特性使能 Skill**: 对转换后的模型做少量的修改，使能某一个AI框架的特性，验证模型使能前后的执行结果是否符合预期  --待规划
- **Bug 分析 Skill**：通过对比测试识别Pytorch+Ascend的bug、MindSpore bug、已知差异和转换错误
- **批量处理**：支持批量转换多个模型
- **详细报告**：生成完整的测试报告和 bug 分析

## 🚀 快速开始

### 安装依赖

```bash
# 安装系统依赖
pip install -r requirements.txt

# 或手动安装
pip install pytest pytest-json-report numpy mindspore torch
```

### 使用方法

#### 方式 1: 转换单个模型

使用 Skill 系统完成模型转换：

```bash
# 1. 解耦模型（生成独立 PyTorch 代码）
# 使用 .cursor/skills/pytorch-mindspore-conversion/SKILL.md 指导

# 2. 转换模型（生成 MindSpore 代码）
# 使用 .cursor/skills/ms-model-conversion/SKILL.md 指导

# 3. 生成测试用例
# 使用 .cursor/skills/test-case-generation/SKILL.md 指导

# 4. 运行测试并分析
# 使用 .cursor/skills/pytorch-mindspore-debugging/SKILL.md 指导
```

#### 方式 2: 批量运行测试

```bash
python tools/batch_run_tests.py --suite mindspore --report test_report.json
```

## 🏗️ Skills 系统架构

本系统通过一系列 Skills 完成模型转换和验证：

```
┌─────────────────────────────────────────────────────────────┐
│                     Skill 系统总览                           │
└─────────────────────────────────────────────────────────────┘

    ┌───────────────────────────────────────────────────────┐
    │  1. pytorch-mindspore-conversion (代码解耦 Skill)       │
    │     功能：解耦 PyTorch 模型代码，移除 transformers 依赖  │
    │     输出：decoupling_code/                              │
    └───────────────────────────────────────────────────────┘
                            │
                            ▼
    ┌───────────────────────────────────────────────────────┐
    │  2. convert-to-pta (转换到PTA Skill) 【规划中】         │
    │     功能：将 PyTorch 代码转换为 PyTorch+Ascend (PTA)  │
    │     输出：pta_code/                                     │
    └───────────────────────────────────────────────────────┘
                            │
                            ▼
    ┌───────────────────────────────────────────────────────┐
    │  3. ms-model-conversion (AI框架转换 Skill)             │
    │     功能：将 PyTorch 代码转换为 MindSpore 代码         │
    │     输出：mindspore_code/                               │
    └───────────────────────────────────────────────────────┘
                            │
                            ▼
    ┌───────────────────────────────────────────────────────┐
    │  4. feature-enablement (特性使能 Skill) 【规划中】      │
    │     功能：使能AI框架特性，验证特性启用前后一致性        │
    │     输出：特性增强后的模型代码                          │
    └───────────────────────────────────────────────────────┘
                            │
                            ▼
    ┌───────────────────────────────────────────────────────┐
    │  5. test-case-generation (测试生成 Skill)              │
    │     功能：生成完整的测试用例套件                        │
    │     输出：test_case/                                    │
    │       - test_modeling.py (PyTorch 测试)                 │
    │       - test_pta_modeling.py (PTA 测试) 【规划中】      │
    │       - test_mindspore_modeling.py (MindSpore 测试)     │
    │       - test_pytorch_mindspore_consistency.py (对比)  │
    └───────────────────────────────────────────────────────┘
                            │
                            ▼
    ┌───────────────────────────────────────────────────────┐
    │  6. pytorch-mindspore-debugging (Bug分析 Skill)        │
    │     功能：运行测试并分析结果，识别问题类型               │
    │     输出：测试报告和问题分类                            │
    │     识别：PTA Bug、MindSpore Bug、已知差异、转换错误    │
    └───────────────────────────────────────────────────────┘
```

## 🔧 可用 Skills

### 核心 Skills

| Skill | 路径 | 功能描述 | 状态 |
|-------|------|----------|------|
| **代码解耦** | `.cursor/skills/pytorch-mindspore-conversion/SKILL.md` | 从 transformers/diffusers 提取独立 PyTorch 代码 | ✅ |
| **转换到PTA** | `.cursor/skills/convert-to-pta/SKILL.md` | PyTorch → PyTorch+Ascend (PTA) 转换 | 🚧 规划中 |
| **AI框架转换** | `.cursor/skills/ms-model-conversion/SKILL.md` | PyTorch → MindSpore 代码转换 | ✅ |
| **特性使能** | `.cursor/skills/feature-enablement/SKILL.md` | 使能AI框架特性并验证一致性 | 🚧 规划中 |
| **测试生成** | `.cursor/skills/test-case-generation/SKILL.md` | 自动生成完整测试套件 | ✅ |
| **Bug分析** | `.cursor/skills/pytorch-mindspore-debugging/SKILL.md` | 运行测试并分析PTA/MindSpore问题 | ✅ |

### 辅助 Skills

| Skill | 路径 | 功能描述 |
|-------|------|----------|
| **根因分析** | `.cursor/skills/root-cause-analysis/SKILL.md` | 系统性根因分析方法论 |
| **规则创建** | `.cursor/skills-cursor/create-rule/SKILL.md` | 创建 Cursor 规则文件 |

## 📁 项目结构

```
pytorch_model_list/
├── .cursor/
│   └── skills/                     # Skills 定义目录
│       ├── pytorch-mindspore-conversion/   # 代码解耦 Skill
│       ├── convert-to-pta/                   # 转换到PTA Skill (规划中)
│       ├── ms-model-conversion/            # AI框架转换 Skill
│       ├── feature-enablement/             # 特性使能 Skill (规划中)
│       ├── test-case-generation/           # 测试生成 Skill
│       └── pytorch-mindspore-debugging/    # Bug分析 Skill
├── models/                         # 模型目录
│   └── <model_name>/               # 单个模型目录
│       ├── decoupling_code/        # 解耦后的 PyTorch 代码 (GPU)
│       ├── pta_code/               # 转换后的 PyTorch+Ascend 代码 (规划中)
│       ├── mindspore_code/         # 转换后的 MindSpore+Ascend 代码
│       └── test_case/              # 测试用例
│           ├── test_modeling.py              # PyTorch (GPU) 测试
│           ├── test_pta_modeling.py          # PTA 测试 (规划中)
│           ├── test_mindspore_modeling.py    # MindSpore 测试
│           └── test_pytorch_mindspore_consistency.py  # 对比测试
├── tools/                          # 工具脚本
│   ├── batch_run_tests.py         # 批量测试运行
│   └── ...
├── docs/                           # 文档
│   ├── BUG_JUDGEMENT_TEMPLATE.md  # Bug 判断模板
│   └── ...
├── test_record/                   # 测试记录
│   ├── 2.7.1_0324_test.txt       # MindSpore 2.7.1 测试结果
│   └── 2.7.1_0324_failure_analysis.md  # 失败分析
├── PyTorch_MindSpore_API_MAPPING.md # API 映射规则
├── PLAN_AI_DRIVEN.md               # 主设计文档
└── requirements.txt                # 依赖文件
```

## 🔍 转换流程（通过 Skills）

### 阶段 1: 代码解耦

使用 **pytorch-mindspore-conversion Skill**：

1. 分析模型依赖
2. 从 transformers/diffusers 提取核心代码
3. 移除 transformers/diffusers 依赖
4. 生成独立的 PyTorch (GPU) 代码到 `decoupling_code/`

### 阶段 2: 转换到PTA 【规划中】

使用 **convert-to-pta Skill**：

1. 应用 PyTorch (GPU) → PyTorch+Ascend (PTA) 适配
2. 添加 Ascend 设备支持
3. 修复 PTA 特定问题
4. 生成 PTA 代码到 `pta_code/`

### 阶段 3: AI框架转换

使用 **ms-model-conversion Skill**：

1. 应用 PyTorch → MindSpore API 映射
2. 转换层定义（Linear、Conv、LayerNorm 等）
3. 转换张量操作（transpose、view、softmax 等）
4. 修复已知差异（Dropout、LayerNorm 参数等）
5. 生成 MindSpore+Ascend 代码到 `mindspore_code/`

### 阶段 4: 特性使能 【规划中】

使用 **feature-enablement Skill**：

1. 识别可优化的模型特性
2. 使能AI框架特性（如算子融合、内存优化等）
3. 验证特性启用前后执行结果一致性
4. 输出特性增强后的模型代码

### 阶段 5: 测试生成

使用 **test-case-generation Skill**：

1. 生成 PyTorch (GPU) 测试用例
2. 生成 PTA 测试用例（规划中）
3. 生成 MindSpore 测试用例
4. 生成一致性对比测试（GPU vs Ascend 数值对比）
5. 输出到 `test_case/`

### 阶段 6: Bug分析

使用 **pytorch-mindspore-debugging Skill**：

1. 运行 PyTorch (GPU) 测试，验证解耦代码正确性
2. 运行 PTA 测试，验证 PTA 代码可运行（规划中）
3. 运行 MindSpore 测试，验证转换代码可运行
4. 运行一致性测试，对比数值输出
5. 分析问题并分类：
   - **PTA Bug**：PyTorch+Ascend 框架问题
   - **MindSpore Bug**：MindSpore 框架问题
   - **已知差异**：预期行为不同（如算子精度差异）
   - **转换错误**：代码转换问题（需要修复）
6. 生成问题报告

## 📖 详细文档

| 文档 | 路径 | 说明 |
|------|------|------|
| **Bug 判断模板** | `docs/BUG_JUDGEMENT_TEMPLATE.md` | Bug 分类和判断标准 |
| **API 映射规则** | `PyTorch_MindSpore_API_MAPPING.md` | PyTorch ↔ MindSpore API 对照 |
| **主设计文档** | `PLAN_AI_DRIVEN.md` | 系统设计说明 |
| **测试结果** | `test_record/` | 历史测试记录 |

## 🎯 系统特性

| 特性 | 说明 | 状态 |
|------|------|------|
| ✅ **Skill 驱动** | 通过标准化 Skills 完成转换流程 | ✅ |
| ✅ **多框架支持** | 支持 PyTorch (GPU)、PyTorch+Ascend (PTA)、MindSpore+Ascend | 🚧 PTA规划中 |
| ✅ **完整测试** | 每个模型包含 PyTorch、PTA、MindSpore、一致性测试 | 🚧 PTA测试中 |
| ✅ **问题识别** | 自动分类 PTA Bug、MindSpore Bug、已知差异、转换错误 | ✅ |
| ✅ **特性使能** | 支持AI框架特性验证 | 🚧 规划中 |
| ✅ **批量处理** | 支持批量运行多个模型的测试 | ✅ |
| ✅ **详细报告** | 生成结构化的测试报告和问题分析 | ✅ |

## 🛠️ 原有功能（模型解耦）

本仓库原本用于存储从 transformers 等代码仓中抽离出来的独立 PyTorch 模型，这些模型可以在不依赖原代码仓的情况下运行。

### 原有目的

- **解耦依赖**：将模型代码从大型框架中解耦，减少依赖和复杂性
- **独立运行**：模型可以在仅安装 PyTorch 的环境中运行
- **简化部署**：便于在生产环境中部署和使用
- **学习研究**：便于深入研究模型内部实现细节
- **定制开发**：方便对模型进行定制和修改

### 原有模型列表

1. **GLM4V**
   - 目录：`models/glm4v/`
   - 类型：多模态视觉语言模型
   - 特性：支持图像和文本输入，适用于视觉问答、图像描述等任务

2. **Qwen3-VL-MOE**
   - 目录：`models/qwen3_vl_moe_standalone/`
   - 类型：多模态视觉语言混合专家模型
   - 特性：采用 MOE 架构，结合视觉和语言能力

3. **Llama4**
   - 目录：`models/llama4/`
   - 类型：大语言模型
   - 特性：高性能文本生成模型

## 💡 使用示例

### 模型转换流程示例

以 BLIP-2 模型为例，完整的转换流程（含规划中功能）：

```
models/blip_2/
├── decoupling_code/              # 阶段 1: 代码解耦 Skill 输出
│   ├── modeling_blip_2.py       # 独立 PyTorch (GPU) 代码
│   └── configuration_blip_2.py
│
├── pta_code/                     # 阶段 2: 转换到PTA Skill 输出 (规划中)
│   ├── modeling_blip_2.py       # PyTorch+Ascend (PTA) 代码
│   └── configuration_blip_2.py
│
├── mindspore_code/               # 阶段 3: AI框架转换 Skill 输出
│   ├── modeling_blip_2.py       # MindSpore+Ascend 代码
│   └── configuration_blip_2.py
│
└── test_case/                    # 阶段 4: 测试生成 Skill 输出
    ├── test_modeling.py                 # PyTorch (GPU) 测试
    ├── test_pta_modeling.py             # PTA 测试 (规划中)
    ├── test_mindspore_modeling.py       # MindSpore 测试
    └── test_pytorch_mindspore_consistency.py  # GPU vs Ascend 对比测试
```

**当前状态**：
- ✅ 代码解耦、AI框架转换、测试生成、Bug分析：已实现
- 🚧 转换到PTA、特性使能：规划中

### 运行测试

```bash
# 运行单个模型的所有测试
cd models/blip_2/test_case
pytest -v

# 运行批量测试
python tools/batch_run_tests.py --suite mindspore --report report.json
```

### 模型使用示例

```python
# BLIP-2 PyTorch (GPU) 示例
from models.blip_2.decoupling_code.modeling_blip_2 import Blip2ForConditionalGeneration
from models.blip_2.decoupling_code.configuration_blip_2 import Blip2Config

config = Blip2Config()
model = Blip2ForConditionalGeneration(config)

# BLIP-2 PyTorch+Ascend (PTA) 示例 - 规划中
# from models.blip_2.pta_code.modeling_blip_2 import Blip2ForConditionalGeneration
# model = Blip2ForConditionalGeneration(config)
# model.to('ascend')  # 使用 Ascend NPU

# BLIP-2 MindSpore+Ascend 示例
from models.blip_2.mindspore_code.modeling_blip_2 import Blip2ForConditionalGeneration
import mindspore

model = Blip2ForConditionalGeneration(config)
```

## 🔄 工作流

### 模型转换工作流

1. **准备阶段**
   - 确定要转换的模型
   - 收集模型配置信息
   - 确认目标框架（PTA / MindSpore / 两者）

2. **执行 Skills**
   - 按顺序执行核心 Skills（根据目标选择）
   - 代码解耦 Skill（必须）
   - 转换到PTA Skill（如需要PTA支持）
   - AI框架转换 Skill（如需要MindSpore支持）
   - 特性使能 Skill（如需要特性验证）
   - 测试生成 Skill（必须）
   - 每个 Skill 生成相应的代码/测试

3. **验证阶段**
   - 运行 GPU (PyTorch) 测试，建立基准
   - 运行 PTA 测试，验证 Ascend 兼容性（规划中）
   - 运行 MindSpore 测试，验证转换正确性
   - 运行一致性测试，对比数值差异
   - 分析问题并修复

4. **完成**
   - 所有测试通过
   - 生成最终报告（包含 PTA 和 MindSpore 结果）

### 手动模型解耦步骤（原有功能）

1. **分析依赖** - 查看模型文件中的导入语句，识别依赖
2. **创建目录** - `mkdir -p models/your_model_name`
3. **复制代码** - 复制模型的主要实现文件和配置
4. **实现工具类** - 实现简化版的配置类和工具函数
5. **修改导入** - 将原框架的导入替换为本地导入
6. **创建测试** - 创建测试脚本验证模型功能
7. **验证运行** - 确保模型可以独立运行

## 最佳实践

### 1. 保持代码简洁

- 只保留必要的代码部分
- 移除原框架中不必要的功能
- 简化配置和参数

### 2. 确保兼容性

- 使用标准的 PyTorch/MindSpore API
- 避免使用框架特定的功能
- 保持模型接口的一致性

### 3. 提供清晰的文档

- 为每个模型提供 README
- 说明模型的功能和用途
- 提供使用示例和测试脚本

### 4. 测试覆盖

- 测试模型的基本功能
- 测试不同的输入场景
- 测试模型在不同设备上的运行

### 5. 版本管理

- 记录模型的来源和版本
- 记录依赖的 PyTorch/MindSpore 版本
- 保持代码的可追溯性

## ❓ 常见问题

### 转换相关

**Q1: 如何使用 Skills 进行模型转换？**

按照以下顺序使用 Skills：

**基础流程（当前可用）**：
1. 阅读 `.cursor/skills/pytorch-mindspore-conversion/SKILL.md` 完成解耦
2. 阅读 `.cursor/skills/ms-model-conversion/SKILL.md` 完成 MindSpore 转换
3. 阅读 `.cursor/skills/test-case-generation/SKILL.md` 生成测试
4. 阅读 `.cursor/skills/pytorch-mindspore-debugging/SKILL.md` 运行分析

**完整流程（含规划中）**：
1. 代码解耦 Skill → 生成 `decoupling_code/` (PyTorch GPU)
2. 转换到PTA Skill → 生成 `pta_code/` (PyTorch+Ascend) 【规划中】
3. AI框架转换 Skill → 生成 `mindspore_code/` (MindSpore+Ascend)
4. 特性使能 Skill → 使能AI框架特性 【规划中】
5. 测试生成 Skill → 生成完整测试套件
6. Bug分析 Skill → 识别 PTA/MindSpore 问题

**Q2: 转换失败怎么办？**

- 查看生成的日志和错误信息
- 检查 API 映射规则：`PyTorch_MindSpore_API_MAPPING.md`
- 参考调试 Skill 的问题排查方法

**Q3: 如何查看测试结果？**

```bash
# 查看批量测试报告 (MindSpore)
cat test_record/2.7.1_0324_test.txt
cat test_record/2.7.1_0324_failure_analysis.md

# 查看批量测试报告 (PTA) - 规划中
# cat test_record/pta_2.7.1_test.txt

# 运行批量测试并生成报告
python tools/batch_run_tests.py --suite mindspore --report report.json
# python tools/batch_run_tests.py --suite pta --report pta_report.json  # 规划中
```

**Q4: 如何运行生成的测试用例？**

```bash
# 运行 PyTorch (GPU) 测试
pytest models/<model_name>/test_case/test_modeling.py -v

# 运行 PTA (PyTorch+Ascend) 测试 - 规划中
# pytest models/<model_name>/test_case/test_pta_modeling.py -v

# 运行 MindSpore (Ascend) 测试
pytest models/<model_name>/test_case/test_mindspore_modeling.py -v

# 运行一致性对比测试 (GPU vs Ascend)
pytest models/<model_name>/test_case/test_pytorch_mindspore_consistency.py -v
```

### 原有功能相关

**Q5: 模型加载失败**

- 检查 PyTorch 版本是否兼容
- 检查依赖库是否正确安装
- 检查模型配置是否正确

**Q6: 性能问题**

- 确保模型在 GPU 上运行（如果可用）
- 检查输入数据的大小和批次
- 考虑使用半精度（FP16）计算

**Q7: 内存不足**

- 减小批次大小
- 减小模型尺寸
- 使用梯度检查点（如果支持）

## 📈 性能指标

基于已验证的 8 个模型：

### 当前状态
- **MindSpore 转换成功率**: 100% (8/8)
- **平均转换时间**: 60 秒/模型
- **每个模型测试文件**: 3 个（PyTorch GPU、MindSpore Ascend、对比测试）
- **系统稳定性**: 无崩溃或错误

### 规划中
- **PTA 转换成功率**: 待验证
- **PTA 测试文件**: 1 个（PyTorch+Ascend）
- **特性使能验证**: 待开发

## 🤝 贡献指南

如果您想贡献新的功能或改进现有系统，请遵循以下步骤：

1. Fork 本仓库
2. 创建您的分支 (`git checkout -b feature/AmazingFeature`)
3. 实现新功能或改进
4. 添加测试脚本
5. 提交您的更改 (`git commit -m 'Add some AmazingFeature'`)
6. 推送到分支 (`git push origin feature/AmazingFeature`)
7. 提交拉取请求

### 贡献方向

**高优先级**：
- 🚧 实现 **convert-to-pta Skill**（转换到PyTorch+Ascend）
- 🚧 实现 **feature-enablement Skill**（特性使能验证）
- 改进现有 Skills（解耦、转换、测试生成、Bug分析）

**持续改进**：
- 改进 API 映射规则（PyTorch ↔ MindSpore ↔ PTA）
- 优化测试用例生成
- 添加更多模型支持
- 改进问题分类逻辑（区分 PTA/MindSpore Bug）
- 添加性能优化 Skills

## 📝 更新日志

### v2.0.0 (2026-03-02)
- ✨ 实现基于 Skills 的自动转换系统
- ✨ 添加 4 个核心 Skills
- ✨ 支持批量运行测试
- ✨ 自动生成高质量测试用例
- ✨ 智能识别 MindSpore 问题
- ✅ 成功验证 8 个模型（100% 成功率）

### v1.0.0 (2024-02-10)
- 🎉 初始版本
- ✅ 支持 PyTorch 模型解耦
- ✅ 添加 GLM4V、Qwen3-VL-MOE 等模型

## 📄 许可证

本仓库中的代码遵循以下许可证：

- 工具和 Skills 代码：MIT License
- 模型代码：遵循原模型的许可证（请查看每个模型目录中的许可证文件）

## 📧 联系方式

如有问题或建议，请通过以下方式联系：

- **Issues**: 提交问题到仓库的 Issues 页面
- **Pull Requests**: 欢迎提交改进建议

## 🙏 致谢

感谢以下项目和团队：

- [Transformers](https://github.com/huggingface/transformers) - 提供了丰富的预训练模型
- [MindSpore](https://www.mindspore.cn/) - 华为开源的深度学习框架
- [PyTorch](https://pytorch.org/) - 开源深度学习框架

---

**注意**：本仓库中的代码主要用于学习和研究目的。在生产环境中使用前，请确保您理解系统的功能和限制，并遵循相关的许可证要求。

**核心目标**：通过标准化的 Skills 流程，帮助完成 PyTorch (GPU) 到 PyTorch+Ascend (PTA) 以及 MindSpore+Ascend 的模型转换，并通过差分测试识别 PTA 和 MindSpore 框架的问题，推动 AI 框架的持续改进。
