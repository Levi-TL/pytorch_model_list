# PyTorch 模型批量转换 MindSpore 项目执行计划

基于 `design_doc.md` 的设计思路，本计划将项目分为 4 个阶段，每个阶段包含具体的任务和交付物。

---

## 阶段 0：基础设施建设（已完成 ✅）

### 目标
建立项目基础设施，包括目录结构、转换规则文档、命名规范等。

### 已完成任务
- [x] 建立项目目录结构
- [x] 编写 `PyTorch_MindSpore_API_MAPPING.md` 转换规则文档
  - 包含系统性转换流程（第 0 节）
  - 详细的 API 映射规则（第 1-7 节）
  - 常见易错点总结（第 8 节）
- [x] 统一文件命名规范（通过目录区分框架，文件名保持一致）
- [x] 完成示例模型转换
  - GLM4v 模型（已完成解耦和转换）
  - BLIP-2 模型（已完成解耦和转换）
  - Llama4 模型（已完成部分转换）

### 交付物
- ✅ 项目目录结构
- ✅ `PyTorch_MindSpore_API_MAPPING.md`（237 行，精简版）
- ✅ 3 个示例模型的完整代码和测试

---

## 阶段 1：模型解耦模块开发（优先级：高）

### 目标
开发自动化工具，将 HuggingFace 模型从 `transformers` 库中解耦为纯 PyTorch 代码。

### 任务列表

#### 1.1 解耦工具设计
- [ ] 设计解耦工具的整体架构
  - 输入：HuggingFace 模型名称或本地路径
  - 输出：解耦后的纯 PyTorch 代码（`decoupling_code/` 目录）
- [ ] 定义解耦规则和策略
  - 识别 `transformers` 库依赖
  - 识别第三方库依赖
  - 保持接口一致性

#### 1.2 依赖分析模块
- [ ] 实现 AST（抽象语法树）分析工具
  - 解析 Python 代码，提取 import 语句
  - 识别 `from transformers import` 的所有依赖
  - 识别第三方库调用（如 `timm`、`einops` 等）
- [ ] 构建依赖图
  - 分析模块间的依赖关系
  - 识别循环依赖
  - 确定解耦顺序

#### 1.3 代码提取模块
- [ ] 实现从 `transformers` 库提取代码的工具
  - 提取模型类（`XxxModel`、`XxxPreTrainedModel`）
  - 提取配置类（`XxxConfig`）
  - 提取工具函数（`utils.py` 中的函数）
- [ ] 实现导入语句重写
  - `from transformers import` → `from .utils import`
  - `from transformers.models.xxx import` → `from .configuration_xxx import`
- [ ] 实现第三方库替换
  - 识别可替换的第三方库调用
  - 用纯 PyTorch 实现替换（如 `einops.rearrange` → PyTorch 操作）
  - 对于无法替换的，创建 stub 或最小实现

#### 1.4 验证模块
- [ ] 实现解耦代码的自动验证
  - 检查语法正确性（`ast.parse`）
  - 检查导入完整性（所有 import 可解析）
  - 检查类/函数签名一致性
- [ ] 实现功能验证
  - 对比解耦前后的模型输出
  - 确保配置加载正确
  - 确保模型可实例化

#### 1.5 工具脚本开发
- [ ] 开发命令行工具 `decouple_model.py`
  ```bash
  python decouple_model.py --model_name "Salesforce/blip2-opt-2.7b" --output_dir models/blip_2/decoupling_code
  ```
- [ ] 支持批量解耦
  ```bash
  python decouple_model.py --model_list models_to_decouple.txt --output_base models/
  ```

### 交付物
- [ ] `tools/decouple_model.py`（解耦工具主脚本）
- [ ] `tools/ast_analyzer.py`（AST 分析工具）
- [ ] `tools/import_rewriter.py`（导入语句重写工具）
- [ ] `tools/validator.py`（验证工具）
- [ ] 解耦工具使用文档（`docs/DECOUPLING_GUIDE.md`）

### 验收标准
- 能够成功解耦至少 5 个不同类型的 HuggingFace 模型
- 解耦后的代码可以独立运行（不依赖 `transformers` 库）
- 解耦前后模型输出一致（数值误差 < 1e-5）

---

## 阶段 2：模型转换模块开发（优先级：高）

### 目标
开发自动化工具，将解耦后的纯 PyTorch 代码转换为 MindSpore 代码。

### 任务列表

#### 2.1 转换引擎设计
- [ ] 设计转换引擎的整体架构
  - 输入：解耦后的 PyTorch 代码（`decoupling_code/`）
  - 输出：MindSpore 代码（`mindspore_code/`）
- [ ] 定义转换规则加载机制
  - 从 `PyTorch_MindSpore_API_MAPPING.md` 加载规则
  - 支持规则的动态扩展和更新

#### 2.2 代码转换模块
- [ ] 实现基于 AST 的代码转换
  - 解析 PyTorch 代码为 AST
  - 遍历 AST 节点，应用转换规则
  - 生成 MindSpore 代码的 AST
  - 将 AST 转回代码
- [ ] 实现基于正则表达式的快速转换（备选方案）
  - 适用于简单的文本替换（如 `nn.Module` → `nn.Cell`）
  - 速度快，但灵活性较低

#### 2.3 转换规则实现
- [ ] 实现模块基类映射（第 1 节）
  - `torch.nn.Module` → `mindspore.nn.Cell`
  - `torch.nn.ModuleList` → `mindspore.nn.CellList`
  - `def forward(` → `def construct(`
- [ ] 实现神经网络层映射（第 2 节）
  - `nn.Linear` → `mint.nn.Linear`
  - `nn.Conv2d` → `mint.nn.Conv2d`
  - `nn.LayerNorm` → `mint.nn.LayerNorm`
- [ ] 实现张量操作映射（第 3 节）
  - `torch.cat` → `mint.cat`
  - `torch.matmul` → `mint.matmul`
  - `torch.softmax` → `mint.softmax`
  - 处理易错 API（位置参数、tuple 参数等）
- [ ] 实现初始化函数映射（第 4 节）
  - `nn.init.normal_` → `init.normal_`
  - `module.named_modules()` → `module.cells_and_names()`
- [ ] 实现激活函数映射（第 5 节）
  - `torch.relu` → `mint.relu`
  - `ACT2FN` 字典转换
- [ ] 实现注意力机制映射（第 6 节）
  - `F.softmax` → `mint.softmax`
  - `F.dropout` → `mint.dropout`
- [ ] 实现工具函数映射（第 7 节）
  - `torch.no_grad()` → `mindspore.no_grad()`

#### 2.4 转换验证模块
- [ ] 实现转换后代码的自动验证
  - 检查语法正确性
  - 检查导入完整性
  - 检查是否还有未转换的 `torch.*` 调用
  - 检查易错 API（使用 `rg` 命令）
- [ ] 实现转换质量报告
  - 统计转换的 API 数量
  - 列出未转换的 API（需要人工处理）
  - 生成转换日志

#### 2.5 工具脚本开发
- [ ] 开发命令行工具 `convert_model.py`
  ```bash
  python convert_model.py --input models/blip_2/decoupling_code --output models/blip_2/mindspore_code
  ```
- [ ] 支持批量转换
  ```bash
  python convert_model.py --model_list models_to_convert.txt
  ```
- [ ] 支持增量转换（只转换修改过的文件）

### 交付物
- [ ] `tools/convert_model.py`（转换工具主脚本）
- [ ] `tools/ast_transformer.py`（AST 转换工具）
- [ ] `tools/rule_loader.py`（规则加载工具）
- [ ] `tools/conversion_validator.py`（转换验证工具）
- [ ] 转换工具使用文档（`docs/CONVERSION_GUIDE.md`）

### 验收标准
- 能够成功转换至少 5 个不同类型的模型
- 转换后的代码可以在 MindSpore 环境中导入（无语法错误）
- 转换覆盖率 > 95%（95% 以上的 PyTorch API 被正确转换）
- 易错 API 检查通过（无 `mint.concat`、`axis=` 关键字参数等）

---

## 阶段 3：测试用例生成模块开发（优先级：中）

### 目标
开发自动化工具，为解耦后的 PyTorch 模型和转换后的 MindSpore 模型生成测试用例。

### 任务列表

#### 3.1 测试用例生成器设计
- [ ] 设计测试用例生成器的整体架构
  - 输入：模型代码（`decoupling_code/` 和 `mindspore_code/`）
  - 输出：测试用例（`test_case/test_xxx.py`）
- [ ] 定义测试用例模板
  - PyTorch 配置测试模板
  - PyTorch 模型测试模板
  - MindSpore 配置测试模板
  - MindSpore 模型测试模板
  - 一致性测试模板

#### 3.2 配置测试生成
- [ ] 实现配置类测试生成
  - 测试默认配置实例化
  - 测试自定义配置实例化
  - 测试配置序列化/反序列化
- [ ] 生成 `test_xxx_config.py`
- [ ] 生成 `test_xxx_mindspore_config.py`

#### 3.3 模型测试生成
- [ ] 实现模型类测试生成
  - 分析模型的 `__init__` 方法，提取必需参数
  - 分析模型的 `forward`/`construct` 方法，提取输入参数
  - 生成合理的输入数据（根据参数类型和形状）
- [ ] 实现输出形状验证
  - 根据模型结构推断输出形状
  - 生成输出形状断言
- [ ] 生成 `test_xxx_modeling.py`
- [ ] 生成 `test_xxx_mindspore_modeling.py`

#### 3.4 一致性测试生成
- [ ] 实现 PyTorch vs MindSpore 一致性测试
  - 使用相同的输入数据
  - 对比输出形状
  - 对比输出数值（可选，需要权重）
- [ ] 生成 `test_pytorch_mindspore_consistency.py`

#### 3.5 测试数据生成
- [ ] 实现智能测试数据生成
  - 根据参数类型生成数据（`torch.Tensor` → 随机张量）
  - 根据参数名推断数据类型（`input_ids` → 整数张量）
  - 根据模型配置生成合理的形状
- [ ] 支持自定义测试数据（通过配置文件）

#### 3.6 工具脚本开发
- [ ] 开发命令行工具 `generate_tests.py`
  ```bash
  python generate_tests.py --model_dir models/blip_2 --output_dir models/blip_2/test_case
  ```
- [ ] 支持批量生成
  ```bash
  python generate_tests.py --model_list models_to_test.txt
  ```

### 交付物
- [ ] `tools/generate_tests.py`（测试生成工具主脚本）
- [ ] `tools/test_templates/`（测试用例模板目录）
- [ ] `tools/data_generator.py`（测试数据生成工具）
- [ ] 测试生成工具使用文档（`docs/TEST_GENERATION_GUIDE.md`）

### 验收标准
- 能够为至少 5 个模型生成完整的测试用例
- 生成的测试用例可以运行（PyTorch 测试通过率 > 90%）
- MindSpore 测试可以正确跳过（如果环境不可用）
- 测试覆盖率：配置测试、模型实例化测试、输出形状测试

---

## 阶段 4：批量验证和持续集成（优先级：中）

### 目标
建立批量验证流程和持续集成系统，持续发现 MindSpore 的 bug 和不兼容问题。

### 任务列表

#### 4.1 批量处理流程
- [ ] 开发端到端的批量处理脚本
  ```bash
  python batch_process.py --model_list popular_models.txt --output_dir models/
  ```
- [ ] 流程包含：
  1. 模型解耦
  2. 模型转换
  3. 测试用例生成
  4. 测试执行
  5. 结果收集

#### 4.2 测试执行和结果收集
- [ ] 实现自动化测试执行
  - 在 PyTorch 环境中运行 PyTorch 测试
  - 在 MindSpore 环境中运行 MindSpore 测试
  - 收集测试结果（通过/失败/跳过）
- [ ] 实现测试结果分析
  - 分类失败原因（语法错误、运行时错误、数值不一致）
  - 识别 MindSpore 的 bug（排除已知差异）
  - 生成 bug 报告

#### 4.3 持续集成配置
- [ ] 配置 CI/CD 流程（GitHub Actions / GitLab CI）
  - 自动运行测试（每次提交时）
  - 生成测试报告
  - 发送通知（测试失败时）
- [ ] 配置定期批量验证
  - 每周运行一次批量验证（覆盖所有模型）
  - 生成周报（新发现的 bug、已修复的 bug）

#### 4.4 结果可视化
- [ ] 开发结果可视化面板
  - 显示模型转换状态（成功/失败）
  - 显示测试通过率（按模型、按类型）
  - 显示 bug 趋势（新增/修复）
- [ ] 生成 HTML 报告
  - 包含详细的测试结果
  - 包含失败用例的堆栈跟踪
  - 包含 bug 分类和优先级

#### 4.5 模型库扩展
- [ ] 选择 HuggingFace 上的热门模型进行验证
  - 视觉模型：CLIP、BLIP-2、ViT、DINO 等
  - 语言模型：BERT、GPT-2、Llama、Qwen 等
  - 多模态模型：GLM4v、Llama3.2-Vision 等
- [ ] 目标：覆盖至少 20 个不同架构的模型

### 交付物
- [ ] `tools/batch_process.py`（批量处理脚本）
- [ ] `tools/test_runner.py`（测试执行脚本）
- [ ] `tools/result_analyzer.py`（结果分析脚本）
- [ ] `.github/workflows/ci.yml`（CI 配置文件）
- [ ] `tools/dashboard/`（结果可视化面板）
- [ ] 批量验证报告（每周更新）

### 验收标准
- 能够批量处理至少 20 个模型
- 测试执行自动化（无需人工干预）
- 结果收集完整（包含所有测试的详细信息）
- 能够识别至少 5 个 MindSpore 的 bug 或不兼容问题

---

## 阶段 5：优化和扩展（优先级：低）

### 目标
优化工具性能，扩展功能，提升用户体验。

### 任务列表

#### 5.1 性能优化
- [ ] 优化解耦工具性能（并行处理、缓存）
- [ ] 优化转换工具性能（增量转换、规则缓存）
- [ ] 优化测试执行性能（并行测试、测试选择）

#### 5.2 功能扩展
- [ ] 支持更多的第三方库替换
- [ ] 支持更复杂的模型结构（如动态图、控制流）
- [ ] 支持权重转换（PyTorch checkpoint → MindSpore checkpoint）
- [ ] 支持模型量化、剪枝等优化

#### 5.3 用户体验优化
- [ ] 开发 Web UI（模型选择、转换、测试）
- [ ] 提供详细的日志和错误提示
- [ ] 提供交互式调试工具

#### 5.4 文档完善
- [ ] 编写完整的用户手册
- [ ] 编写开发者文档
- [ ] 提供示例和教程
- [ ] 录制演示视频

### 交付物
- [ ] 性能优化报告
- [ ] 新功能文档
- [ ] Web UI（可选）
- [ ] 完整的用户手册和开发者文档

---

## 里程碑和时间规划

| 阶段 | 预计工作量 | 关键里程碑 | 依赖 |
|------|-----------|-----------|------|
| 阶段 0 | - | ✅ 已完成 | - |
| 阶段 1 | 2-3 周 | 解耦工具可用，能够解耦 5 个模型 | 阶段 0 |
| 阶段 2 | 2-3 周 | 转换工具可用，能够转换 5 个模型 | 阶段 1 |
| 阶段 3 | 1-2 周 | 测试生成工具可用，能够生成完整测试 | 阶段 2 |
| 阶段 4 | 2-3 周 | 批量验证流程建立，发现首批 bug | 阶段 3 |
| 阶段 5 | 持续进行 | 工具优化和功能扩展 | 阶段 4 |

**总预计时间**：7-11 周（不包括阶段 5）

---

## 风险和挑战

### 技术风险
1. **第三方库依赖复杂**
   - 风险：某些模型依赖大量第三方库，难以完全解耦
   - 缓解：优先选择依赖简单的模型，逐步扩展

2. **API 差异难以自动处理**
   - 风险：某些 PyTorch API 在 MindSpore 中没有直接对应
   - 缓解：维护一个"不支持 API"列表，人工处理或跳过

3. **数值精度问题**
   - 风险：PyTorch 和 MindSpore 的数值计算可能有微小差异
   - 缓解：设置合理的误差阈值，区分 bug 和正常差异

### 资源风险
1. **计算资源**
   - 风险：批量测试需要大量计算资源
   - 缓解：使用云服务器，优化测试选择

2. **人力资源**
   - 风险：项目规模较大，需要多人协作
   - 缓解：模块化设计，明确分工

---

## 成功指标

### 短期目标（3 个月）
- [ ] 成功解耦和转换 10 个 HuggingFace 模型
- [ ] 生成完整的测试用例（配置、模型、一致性）
- [ ] 发现至少 5 个 MindSpore 的 bug 或不兼容问题
- [ ] 工具可以被其他开发者使用（有文档、有示例）

### 长期目标（6-12 个月）
- [ ] 覆盖 50+ 个不同架构的模型
- [ ] 建立持续集成流程，每周自动验证
- [ ] 转换成功率 > 80%（80% 的模型可以成功转换并运行）
- [ ] 为 MindSpore 社区贡献 bug 报告和改进建议

---

## 下一步行动

### 立即开始（本周）
1. [ ] 确认阶段 1 的技术方案（AST vs 正则表达式）
2. [ ] 搭建解耦工具的基础框架
3. [ ] 选择 3-5 个模型作为第一批解耦目标

### 近期计划（本月）
1. [ ] 完成阶段 1 的核心功能（依赖分析、代码提取）
2. [ ] 开始阶段 2 的设计（转换引擎架构）
3. [ ] 编写详细的技术文档

---

## 附录

### 参考资料
- `design_doc.md`：项目设计文档
- `PyTorch_MindSpore_API_MAPPING.md`：API 映射规则
- HuggingFace Transformers 文档
- MindSpore 官方文档

### 相关工具
- AST 分析：`ast` 模块（Python 标准库）
- 代码格式化：`black`、`autopep8`
- 静态分析：`pylint`、`mypy`
- 测试框架：`pytest`
- CI/CD：GitHub Actions、GitLab CI

### 团队分工建议
- **模块 1（解耦）**：需要熟悉 Python AST 和 HuggingFace 库结构
- **模块 2（转换）**：需要熟悉 PyTorch 和 MindSpore API
- **模块 3（测试）**：需要熟悉测试框架和测试用例设计
- **模块 4（集成）**：需要熟悉 CI/CD 和自动化流程
