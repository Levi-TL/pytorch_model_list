# AI 驱动的 PyTorch → MindSpore 自动化转换与验证系统

## 项目愿景

**输入**：一个 PyTorch 模型（HuggingFace 模型名称或本地路径）  
**输出**：完整的 MindSpore + Ascend 代码 + 可执行的对比测试用例  
**核心目标**：通过 PyTorch vs MindSpore 的对比测试，自动识别 MindSpore 的 bug 和不兼容问题

---

## 核心目标（重要！）

### 主要目标
🎯 **发现 MindSpore 的 bug**，而非仅仅完成代码转换

### 实现路径
```
PyTorch 模型 
    ↓ (AI 自动解耦 → 完全解耦、可独立运行，无 transformers 依赖)
纯 PyTorch 代码（仅依赖 torch + 标准库）
    ↓ (AI 自动转换)
MindSpore 代码
    ↓ (AI 自动生成测试)
对比测试用例 (PyTorch vs MindSpore)
    ↓ (在 MindSpore 环境运行)
测试结果分析
    ↓
识别 MindSpore bug / 不兼容问题
```

### 成功标准
- ✅ 生成的测试用例可以正确运行
- ✅ 能够对比 PyTorch 和 MindSpore 的输出
- ✅ 能够识别差异并分类（bug / 已知差异 / 数值误差）
- ✅ 生成详细的 bug 报告

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    用户输入                                        │
│  python auto_convert.py --model "Salesforce/blip2-opt-2.7b"    │
└────────────────────┬────────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────────┐
│              AI Agent 编排器 (Orchestrator)                      │
│  - 理解用户意图                                                   │
│  - 制定执行计划                                                   │
│  - 调度各个 AI Agent                                             │
│  - 监控执行进度                                                   │
└────────────────────┬────────────────────────────────────────────┘
                     │
        ┌────────────┼────────────┬────────────┐
        │            │            │            │
        ▼            ▼            ▼            ▼
┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
│ Agent 1  │  │ Agent 2  │  │ Agent 3  │  │ Agent 4  │
│ 模型解耦  │  │ 模型转换  │  │ 测试生成  │  │ Bug识别  │
└────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘
     │            │            │            │
     ▼            ▼            ▼            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      输出                                         │
│  models/blip_2/                                                 │
│  ├── decoupling_code/     (完全解耦的纯 PyTorch 代码，可独立运行)  │
│  ├── mindspore_code/      (MindSpore + Ascend 代码)             │
│  ├── test_case/           (对比测试用例)                         │
│  └── bug_reports/         (Bug 报告和分析)                       │
└─────────────────────────────────────────────────────────────────┘
```

---

## 知识库和示例

### 唯一示例模型：BLIP-2
```
models/blip_2/
├── decoupling_code/        # 解耦参考示例（完全解耦、可独立运行，无 transformers 依赖）
│   ├── utils.py            # 必须：包含 PreTrainedConfig、PreTrainedModel、ModelOutput、ACT2FN 等
│   ├── configuration_blip_2.py
│   ├── modeling_blip_2.py
│   └── auto_stub.py
├── mindspore_code/         # 作为转换的参考示例
│   ├── utils.py
│   ├── configuration_blip_2.py
│   └── modeling_blip_2.py
└── test_case/              # 作为测试生成的参考示例
    ├── test_blip_2_config.py
    ├── test_blip_2_modeling.py
    ├── test_blip_2_mindspore_config.py
    ├── test_blip_2_mindspore_modeling.py
    └── test_pytorch_mindspore_consistency.py  # 关键！对比测试
```

### 知识库
- `PyTorch_MindSpore_API_MAPPING.md`：转换规则与易错点
- `issue_list.md`：MindSpore 框架约束或问题登记
- `issue_repro_examples/`：最小复现示例（PyTorch vs MindSpore 对比）
- BLIP-2 示例：唯一的参考示例

### 其他模型
- GLM4v、Llama4 等模型**不作为示例**
- 这些模型将在后续实时刷新（作为验证对象）

---

## 阶段规划

### 阶段 0：基础设施（已完成 ✅）

**已有资源**：
- ✅ `PyTorch_MindSpore_API_MAPPING.md`（转换规则知识库）
- ✅ BLIP-2 完整示例（唯一参考示例）
- ✅ 项目目录结构

---

### 阶段 1：AI Agent 基础框架（优先级：最高）

#### 目标
构建 AI Agent 的基础框架，支持多 Agent 协作和工具调用。

#### 技术选型
**推荐方案：基于 LangGraph + Claude 3.5 Sonnet**
- LangGraph：Agent 编排框架
- Claude 3.5 Sonnet：底层 LLM（200K 上下文）
- Cursor MCP：工具调用能力

#### 核心组件

##### 1.1 Orchestrator Agent
```python
# tools/agents/orchestrator.py

class OrchestratorAgent:
    """
    总控 Agent，负责制定计划和调度子 Agent
    
    核心职责：
    1. 分析输入模型
    2. 制定执行计划
    3. 调度子 Agent（解耦 → 转换 → 测试 → Bug识别）
    4. 监控执行进度
    5. 汇总结果
    """
    
    def __init__(self, llm, tools, memory):
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.knowledge_base = {
            "mapping_rules": "PyTorch_MindSpore_API_MAPPING.md",
            "reference_example": "models/blip_2",  # 唯一参考示例
            "design_doc": "design_doc.md"
        }
    
    def convert_and_test(self, model_input: str):
        """
        主流程：转换模型并生成对比测试
        
        重点：不仅转换代码，更要生成能发现 bug 的测试用例
        """
        # 1. 分析模型
        model_info = self.analyze_model(model_input)
        
        # 2. 制定计划（强调测试的重要性）
        plan = self.create_plan(model_info)
        
        # 3. 执行计划
        result = self.execute_plan(plan)
        
        # 4. 运行测试并分析结果（核心步骤！）
        test_results = self.run_tests_and_analyze(result)
        
        return result, test_results
    
    def create_plan(self, model_info):
        """制定计划，强调测试的重要性"""
        prompt = f"""
        基于以下模型信息，制定转换和测试计划：
        {model_info}
        
        参考知识库：
        - 转换规则：{self.knowledge_base["mapping_rules"]}
        - 唯一参考示例：{self.knowledge_base["reference_example"]}
        
        重要提醒：
        本项目的核心目标是**发现 MindSpore 的 bug**，而非仅仅完成代码转换。
        因此，测试用例的质量至关重要！
        
        请制定详细的步骤，特别关注：
        1. 解耦步骤（需要提取哪些文件）
        2. 转换步骤（需要转换哪些 API）
        3. 测试步骤（重点！）
           - 生成哪些对比测试（PyTorch vs MindSpore）
           - 测试哪些关键功能点
           - 如何验证数值一致性
        4. Bug 识别步骤
           - 如何分类测试失败（bug / 已知差异 / 数值误差）
           - 如何生成 bug 报告
        """
        return self.llm.invoke(prompt)
```

##### 1.2 工具集
```python
# tools/agents/tools.py

class AgentTools:
    """AI Agent 可调用的工具集"""
    
    # 文件操作
    @staticmethod
    def read_file(path: str) -> str:
        """读取文件内容"""
        pass
    
    @staticmethod
    def write_file(path: str, content: str):
        """写入文件"""
        pass
    
    # 代码分析
    @staticmethod
    def parse_python(code: str) -> dict:
        """解析 Python 代码（AST）"""
        pass
    
    @staticmethod
    def search_code(pattern: str, path: str) -> list:
        """搜索代码"""
        pass
    
    # 命令执行
    @staticmethod
    def run_command(cmd: str) -> str:
        """执行命令"""
        pass
    
    # 测试执行（新增！）
    @staticmethod
    def run_pytest(test_dir: str, markers: str = None) -> dict:
        """
        运行 pytest 测试
        
        Args:
            test_dir: 测试目录
            markers: pytest markers（如 "pytorch" 或 "mindspore"）
        
        Returns:
            {
                "passed": 10,
                "failed": 2,
                "skipped": 1,
                "failures": [
                    {
                        "test": "test_model_forward",
                        "error": "AssertionError: shape mismatch",
                        "traceback": "..."
                    }
                ]
            }
        """
        pass
    
    # Bug 分析（新增！）
    @staticmethod
    def compare_outputs(pytorch_output, mindspore_output) -> dict:
        """
        对比 PyTorch 和 MindSpore 的输出
        
        Returns:
            {
                "shape_match": True/False,
                "dtype_match": True/False,
                "numerical_diff": 0.001,  # 最大数值差异
                "is_acceptable": True/False  # 是否在可接受范围内
            }
        """
        pass
```

#### 交付物
- [ ] `tools/agents/orchestrator.py`
- [ ] `tools/agents/tools.py`
- [ ] `tools/agents/memory.py`
- [ ] `tools/agents/base.py`

---

### 阶段 2：解耦 Agent（优先级：高）

#### 目标
自动将 HuggingFace 模型解耦为**完全解耦、可独立运行**的纯 PyTorch 代码。

#### 核心要求（必须满足）

**DecoupleAgent 输出的 decoupling_code 必须：**

1. **完全解耦**：**零依赖** transformers 包，禁止任何 `from transformers` 或 `from ...xxx`（指向 transformers 的）导入
2. **可独立运行**：仅依赖 `torch` + Python 标准库（及必要的 numpy 等），可在无 transformers 环境下直接运行
3. **自包含**：所有依赖必须在 decoupling_code 目录内实现或引用本地模块

#### 解耦规则（强制）

| 原导入 | 处理方式 | 说明 |
|--------|----------|------|
| `from transformers.xxx` | 删除或改为本地实现 | 禁止保留 |
| `from ...utils import logging` | 在本地 `utils.py` 实现 `logging` | 需提取或实现 |
| `from ...configuration_utils import PreTrainedConfig` | 在本地 `utils.py` 实现 `PreTrainedConfig` | 参考 BLIP-2 |
| `from ...modeling_utils import PreTrainedModel` | 在本地 `utils.py` 实现 `PreTrainedModel` | 参考 BLIP-2 |
| `from ...modeling_outputs import ModelOutput` | 在本地 `utils.py` 实现 `ModelOutput` 等 | 参考 BLIP-2 |
| `from ...activations import ACT2FN` | 在本地 `utils.py` 实现 `ACT2FN` | 参考 BLIP-2 |
| `from ...cache_utils import Cache` | 在本地 `utils.py` 实现 `Cache` | 参考 BLIP-2 |
| `from ..auto import AutoModel` | 在本地 `auto_stub.py` 提供 stub | 参考 BLIP-2 |

#### 输出文件结构（必须）

```
decoupling_code/
├── utils.py              # 必须！包含 PreTrainedConfig、PreTrainedModel、ModelOutput、ACT2FN、Cache、logging 等
├── configuration_xxx.py  # 仅 from .utils import
├── modeling_xxx.py       # 仅 from .utils import, from .configuration_xxx import
├── auto_stub.py          # 如需 AutoModel，提供本地 stub
└── 其他模型相关文件
```

#### 验证标准（解耦完成的必要条件）

- [ ] `grep -r "transformers" decoupling_code/` 无匹配
- [ ] `grep -r "from \.\.\." decoupling_code/` 无匹配（无指向父包的相对导入）
- [ ] 存在 `utils.py`，且包含所有被引用的基础类/函数
- [ ] `python -c "from decoupling_code.modeling_xxx import *"` 可成功导入（在仅安装 torch 的环境）

#### 参考示例
**唯一参考**：`models/blip_2/decoupling_code/`（该示例已满足完全解耦、可独立运行）

#### 核心逻辑
```python
# tools/agents/decouple_agent.py

class DecoupleAgent:
    """
    解耦 Agent：产出完全解耦、可独立运行的纯 PyTorch 代码
    
    强制要求：
    - 输出代码零依赖 transformers
    - 必须在 decoupling_code 内提供 utils.py，实现所有被引用的基础类
    - 参考示例：models/blip_2/decoupling_code/
    """
    
    def execute(self, task: dict) -> dict:
        """执行解耦任务"""
        
        prompt = f"""
        将 HuggingFace 模型 {task["model_name"]} 解耦为**完全解耦、可独立运行**的纯 PyTorch 代码。
        
        参考示例（唯一参考，已满足完全解耦）：
        {self.tools.read_file("models/blip_2/decoupling_code/utils.py")[:2000]}
        {self.tools.read_file("models/blip_2/decoupling_code/modeling_blip_2.py")[:3000]}
        
        解耦规则（必须严格遵守）：
        1. 从 transformers 提取模型代码
        2. 将所有 transformers 相关导入替换为本地实现
        3. 必须生成 utils.py，包含：PreTrainedConfig、PreTrainedModel、ModelOutput、
           ACT2FN、Cache、logging 等所有被引用项
        4. 禁止保留：from transformers、from ...、from ..（指向 transformers 的）
        5. 保持接口和逻辑不变
        6. 输出代码仅依赖 torch + 标准库
        
        输出文件（必须）：
        - utils.py（包含所有基础类/函数）
        - configuration_xxx.py
        - modeling_xxx.py
        - auto_stub.py（如需要 AutoModel）
        
        完成后必须通过验证：
        - grep 无 transformers 导入
        - 可独立导入运行
        """
        
        return self.llm.invoke(prompt, tools=self.tools)
```

#### 交付物
- [ ] `tools/agents/decouple_agent.py`

---

### 阶段 3：转换 Agent（优先级：高）

#### 目标
自动将纯 PyTorch 代码转换为 MindSpore 代码，遵循**结构对齐、逐一替换**原则。

#### 转换原则（必须遵守）

- **结构对齐、逐一替换**：源文件与目标文件结构一一对应，类数、方法数、分支数一致，代码行数接近
- **禁止精简实现**：不得做「仅主路径」「精简版」；必须完整覆盖所有类、分支、可选参数
- **仅替换框架 API**：torch→mint、nn.Module→nn.Cell、forward→construct，逻辑/docstring 不变

#### 参考示例
**唯一参考**：`models/blip_2/mindspore_code/`

#### 核心逻辑
```python
# tools/agents/convert_agent.py

class ConvertAgent:
    """
    转换 Agent
    
    参考示例：models/blip_2/mindspore_code/
    """
    
    def execute(self, task: dict) -> dict:
        """执行转换任务"""
        
        prompt = f"""
        将纯 PyTorch 代码转换为 MindSpore 代码。
        
        转换规则（必须严格遵守）：
        {self.tools.read_file("PyTorch_MindSpore_API_MAPPING.md")}
        
        参考示例（唯一参考）：
        PyTorch 版本：
        {self.tools.read_file("models/blip_2/decoupling_code/modeling_blip_2.py")[:2000]}
        
        MindSpore 版本：
        {self.tools.read_file("models/blip_2/mindspore_code/modeling_blip_2.py")[:2000]}
        
        关键要求：
        1. 结构对齐：N 个类→N 个类，不删减、不合并，代码行数接近
        2. 严格按照映射规则转换所有 API（见 PyTorch_MindSpore_API_MAPPING.md）
        3. 易错点：mint.cat（非 concat）、位置参数、zeros 用 tuple、dtype 用 mindspore.int32（非 mint.int64）
        4. 保持文件名一致（不加 _ms 后缀）
        
        转换后必须验证：
        - 无语法错误
        - 无 torch 残留
        - 无易错 API
        """
        
        return self.llm.invoke(prompt, tools=self.tools)
```

#### 交付物
- [ ] `tools/agents/convert_agent.py`

---

### 阶段 4：测试生成 Agent（优先级：最高！）

#### 目标
生成高质量的对比测试用例，能够有效发现 MindSpore 的 bug。

#### 参考示例
**唯一参考**：`models/blip_2/test_case/`

#### 核心逻辑
```python
# tools/agents/test_generator_agent.py

class TestGeneratorAgent:
    """
    测试生成 Agent
    
    核心目标：生成能够发现 MindSpore bug 的测试用例
    参考示例：models/blip_2/test_case/
    """
    
    def execute(self, task: dict) -> dict:
        """执行测试生成任务"""
        
        prompt = f"""
        为以下模型生成完整的测试用例。
        
        模型目录：{task["model_dir"]}
        
        参考示例（唯一参考）：
        {self.tools.read_file("models/blip_2/test_case/test_blip_2_modeling.py")}
        {self.tools.read_file("models/blip_2/test_case/test_blip_2_mindspore_modeling.py")}
        {self.tools.read_file("models/blip_2/test_case/test_pytorch_mindspore_consistency.py")}
        
        重要提醒：
        本项目的核心目标是**发现 MindSpore 的 bug**！
        因此，测试用例必须：
        
        1. **对比测试（最重要！）**
           - 生成 PyTorch 和 MindSpore 的对比测试
           - 使用相同的输入数据
           - 对比输出形状、数据类型、数值
           - 设置合理的误差阈值（如 1e-5）
        
        2. **覆盖关键功能点**
           - 模型实例化
           - forward/construct 方法
           - 各个子模块（如 Vision、QFormer）
           - 边界情况（如空输入、极大输入）
        
        3. **可执行性**
           - 测试可以在 PyTorch 环境运行
           - 测试可以在 MindSpore 环境运行（使用 pytest.importorskip）
           - 测试失败时提供清晰的错误信息
        
        4. **测试分类**
           - 使用 pytest markers 区分（@pytest.mark.pytorch / @pytest.mark.mindspore）
           - 方便单独运行 PyTorch 或 MindSpore 测试
        
        生成以下测试文件：
        1. test_xxx_config.py（配置测试）
        2. test_xxx_modeling.py（PyTorch 模型测试）
        3. test_xxx_mindspore_config.py（MindSpore 配置测试）
        4. test_xxx_mindspore_modeling.py（MindSpore 模型测试）
        5. test_pytorch_mindspore_consistency.py（对比测试，最重要！）
        """
        
        return self.llm.invoke(prompt, tools=self.tools)
    
    def generate_consistency_test(self, model_interface: dict) -> str:
        """
        生成对比测试（核心！）
        
        这是最重要的测试，用于发现 MindSpore 的 bug
        """
        prompt = f"""
        生成 PyTorch vs MindSpore 的对比测试。
        
        模型接口：
        {model_interface}
        
        参考示例：
        {self.tools.read_file("models/blip_2/test_case/test_pytorch_mindspore_consistency.py")}
        
        测试要求：
        1. 使用相同的配置和输入数据
        2. 分别运行 PyTorch 和 MindSpore 模型
        3. 对比输出：
           - 形状是否一致
           - 数据类型是否一致
           - 数值是否在误差范围内（如 1e-5）
        4. 如果不一致，提供详细的差异信息
        5. 使用 pytest.mark.consistency 标记
        
        示例测试结构：
        ```python
        @pytest.mark.consistency
        def test_model_output_consistency():
            # 1. 创建相同的配置
            config = create_config()
            
            # 2. 创建相同的输入
            inputs = create_inputs(config)
            
            # 3. PyTorch 模型
            pytorch_model = PyTorchModel(config)
            pytorch_output = pytorch_model(**inputs)
            
            # 4. MindSpore 模型
            mindspore_model = MindSporeModel(config)
            mindspore_output = mindspore_model(**inputs)
            
            # 5. 对比输出
            assert pytorch_output.shape == mindspore_output.shape, "Shape mismatch"
            assert pytorch_output.dtype == mindspore_output.dtype, "Dtype mismatch"
            
            # 6. 数值对比
            diff = abs(pytorch_output - mindspore_output).max()
            assert diff < 1e-5, f"Numerical difference too large: {diff}"
        ```
        
        返回完整的测试代码。
        """
        
        return self.llm.invoke(prompt)
```

#### 交付物
- [ ] `tools/agents/test_generator_agent.py`
- [ ] 重点：生成高质量的对比测试

---

### 阶段 5：Bug 识别和分析 Agent（优先级：最高！）

#### 目标
运行测试，分析结果，识别 MindSpore 的 bug。

#### 核心逻辑
```python
# tools/agents/bug_analyzer_agent.py

class BugAnalyzerAgent:
    """
    Bug 分析 Agent
    
    核心职责：
    1. 运行测试用例
    2. 分析测试结果
    3. 分类失败原因（bug / 已知差异 / 数值误差）
    4. 生成 bug 报告
    """
    
    def execute(self, task: dict) -> dict:
        """执行 bug 分析任务"""
        test_dir = task["test_dir"]
        
        # 1. 运行 PyTorch 测试
        pytorch_results = self.run_pytorch_tests(test_dir)
        
        # 2. 运行 MindSpore 测试
        mindspore_results = self.run_mindspore_tests(test_dir)
        
        # 3. 运行对比测试
        consistency_results = self.run_consistency_tests(test_dir)
        
        # 4. 分析结果
        analysis = self.analyze_results(pytorch_results, mindspore_results, consistency_results)
        
        # 5. 生成 bug 报告
        bug_report = self.generate_bug_report(analysis)
        
        return {
            "pytorch_results": pytorch_results,
            "mindspore_results": mindspore_results,
            "consistency_results": consistency_results,
            "analysis": analysis,
            "bug_report": bug_report
        }
    
    def run_pytorch_tests(self, test_dir: str) -> dict:
        """运行 PyTorch 测试"""
        cmd = f"pytest {test_dir} -m pytorch -v --tb=short"
        result = self.tools.run_command(cmd)
        return self.parse_pytest_output(result)
    
    def run_mindspore_tests(self, test_dir: str) -> dict:
        """运行 MindSpore 测试"""
        cmd = f"pytest {test_dir} -m mindspore -v --tb=short"
        result = self.tools.run_command(cmd)
        return self.parse_pytest_output(result)
    
    def run_consistency_tests(self, test_dir: str) -> dict:
        """运行对比测试（最重要！）"""
        cmd = f"pytest {test_dir} -m consistency -v --tb=short"
        result = self.tools.run_command(cmd)
        return self.parse_pytest_output(result)
    
    def analyze_results(self, pytorch_results, mindspore_results, consistency_results) -> dict:
        """
        分析测试结果
        
        分类失败原因：
        1. PyTorch 测试失败 → 解耦代码有问题
        2. MindSpore 测试失败 → 转换代码有问题或 MindSpore bug
        3. 对比测试失败 → MindSpore bug 或已知差异
        """
        prompt = f"""
        分析以下测试结果，识别 MindSpore 的 bug。
        
        PyTorch 测试结果：
        {pytorch_results}
        
        MindSpore 测试结果：
        {mindspore_results}
        
        对比测试结果：
        {consistency_results}
        
        分析要求：
        1. 如果 PyTorch 测试失败，说明解耦代码有问题（不是 MindSpore bug）
        2. 如果 MindSpore 测试失败，分析原因：
           - 转换代码错误？（检查是否符合映射规则）
           - MindSpore API 不支持？（可能是 bug）
           - MindSpore 行为异常？（可能是 bug）
        3. 如果对比测试失败，分析差异：
           - 形状不一致？（可能是 bug）
           - 数据类型不一致？（可能是 bug）
           - 数值差异过大？（可能是 bug 或已知差异）
        
        参考已知差异（从映射规则文档中提取）：
        {self.get_known_differences()}
        
        返回分析结果：
        {{
            "bugs": [
                {{
                    "type": "shape_mismatch",
                    "test": "test_model_forward",
                    "description": "MindSpore 输出形状与 PyTorch 不一致",
                    "pytorch_shape": "(2, 32, 768)",
                    "mindspore_shape": "(2, 31, 768)",
                    "severity": "high",
                    "is_known_issue": false
                }}
            ],
            "known_differences": [
                {{
                    "type": "numerical_precision",
                    "description": "浮点数精度差异",
                    "max_diff": 1e-6,
                    "is_acceptable": true
                }}
            ],
            "conversion_errors": [
                {{
                    "file": "modeling_xxx.py",
                    "line": 123,
                    "error": "使用了 mint.concat 而非 mint.cat"
                }}
            ]
        }}
        """
        
        return self.llm.invoke(prompt)
    
    def generate_bug_report(self, analysis: dict) -> str:
        """
        生成 bug 报告
        
        报告格式：
        - 标题：简洁描述
        - 严重程度：high / medium / low
        - 复现步骤：详细的复现代码
        - 预期行为：PyTorch 的行为
        - 实际行为：MindSpore 的行为
        - 环境信息：MindSpore 版本、Ascend 版本等
        """
        prompt = f"""
        基于以下分析结果，生成详细的 bug 报告。
        
        分析结果：
        {analysis}
        
        报告格式（Markdown）：
        
        # Bug 报告：[简洁标题]
        
        ## 基本信息
        - 严重程度：high / medium / low
        - 发现时间：{datetime.now()}
        - 模型：{self.memory.retrieve("model_name")}
        - MindSpore 版本：[从环境获取]
        
        ## 问题描述
        [详细描述问题]
        
        ## 复现步骤
        ```python
        # 最小复现代码
        import mindspore
        ...
        ```
        
        ## 预期行为（PyTorch）
        ```
        输出形状：(2, 32, 768)
        输出值：[...]
        ```
        
        ## 实际行为（MindSpore）
        ```
        输出形状：(2, 31, 768)  # 不一致！
        输出值：[...]
        ```
        
        ## 差异分析
        [分析为什么会出现这个差异]
        
        ## 相关代码
        [指出可能有问题的 MindSpore 代码位置]
        
        为每个 bug 生成一个独立的报告。
        """
        
        return self.llm.invoke(prompt)
```

#### 交付物
- [ ] `tools/agents/bug_analyzer_agent.py`
- [ ] Bug 报告模板
- [ ] Bug 分类规则

---

### 问题定位调试流程（Bug 分析 Agent 必须遵循）

当测试失败时，需判定是 **MindSpore 框架约束/ bug** 还是 **转换问题**，并采取对应动作。

#### 流程步骤

```
测试失败
    │
    ▼
步骤 1：最小化复现
    │ 从完整调用逐步精简，得到最小可运行脚本（数十行内）
    ▼
步骤 2：对称对比
    │ 同一逻辑下：PyTorch 版本 vs MindSpore 版本（仅 API 替换）
    ▼
步骤 3：判定
    ├─ PyTorch 成功 + MindSpore 失败 + 可复现 → 倾向 MindSpore 框架约束/bug
    │   └→ 生成简化用例 → issue_repro_examples/issue_N_*.py
    │   └→ 登记到 issue_list.md
    │
    ├─ MindSpore 成功（等价调用）→ 倾向转换问题
    │   └→ 在 PyTorch_MindSpore_API_MAPPING.md 中补充映射/易错点
    │
    └─ 无法复现 → 继续排查（配置、数据、业务逻辑）
```

#### 判定规则

| 现象 | 判定 | 后续动作 |
|------|------|----------|
| PyTorch 成功、MindSpore 失败、最小脚本可复现 | **MindSpore 框架约束或 bug** | 生成 `issue_repro_examples/issue_N_*.py`，登记 `issue_list.md` |
| 等价调用下 MindSpore 成功 | **转换问题** | 在 `PyTorch_MindSpore_API_MAPPING.md` 中补充规则 |
| 最小化后无法复现 | 配置/数据/逻辑差异 | 继续缩小范围，必要时检查框架版本 |

#### 输出与归档

- **框架问题**：`issue_repro_examples/issue_N_*.py`（可运行示例） + `issue_list.md`（条目）
- **转换问题**：`PyTorch_MindSpore_API_MAPPING.md` 第 8.1 节易错点或新增映射

#### 参考

- 复现示例：`issue_repro_examples/`
- 框架问题登记：`issue_list.md`
- 映射规则：`PyTorch_MindSpore_API_MAPPING.md`

---

### 阶段 6：端到端集成（优先级：高）

#### 目标
将所有 Agent 集成为一个端到端的自动化流程。

#### 命令行工具
```python
# auto_convert.py

import argparse
from tools.agents.orchestrator import OrchestratorAgent

def main():
    parser = argparse.ArgumentParser(
        description="AI-driven PyTorch to MindSpore converter and bug finder"
    )
    parser.add_argument("--model", required=True, help="HuggingFace model name")
    parser.add_argument("--output", default="models", help="Output directory")
    parser.add_argument("--run-tests", action="store_true", help="Run tests after conversion")
    parser.add_argument("--generate-report", action="store_true", help="Generate bug report")
    args = parser.parse_args()
    
    # 初始化
    orchestrator = OrchestratorAgent(...)
    
    # 执行转换
    print(f"Converting {args.model}...")
    result, test_results = orchestrator.convert_and_test(args.model)
    
    # 输出结果
    if result["success"]:
        print(f"✅ Conversion successful!")
        print(f"Output: {result['output_dir']}")
        
        if args.run_tests:
            print("\n📊 Test Results:")
            print(f"  PyTorch tests: {test_results['pytorch_results']['passed']}/{test_results['pytorch_results']['total']}")
            print(f"  MindSpore tests: {test_results['mindspore_results']['passed']}/{test_results['mindspore_results']['total']}")
            print(f"  Consistency tests: {test_results['consistency_results']['passed']}/{test_results['consistency_results']['total']}")
            
            if test_results['analysis']['bugs']:
                print(f"\n🐛 Found {len(test_results['analysis']['bugs'])} potential bugs!")
                for bug in test_results['analysis']['bugs']:
                    print(f"  - {bug['type']}: {bug['description']}")
                
                if args.generate_report:
                    report_path = f"{result['output_dir']}/bug_reports/report.md"
                    print(f"\n📝 Bug report saved to: {report_path}")
    else:
        print(f"❌ Conversion failed!")
        for error in result["errors"]:
            print(f"  - {error}")

if __name__ == "__main__":
    main()
```

#### 使用示例
```bash
# 基本使用：转换模型
python auto_convert.py --model "Salesforce/blip2-opt-2.7b"

# 转换并运行测试
python auto_convert.py --model "Salesforce/blip2-opt-2.7b" --run-tests

# 转换、测试、生成 bug 报告
python auto_convert.py --model "Salesforce/blip2-opt-2.7b" --run-tests --generate-report

# 输出示例：
# Converting Salesforce/blip2-opt-2.7b...
# [10%] Analyzing model...
# [30%] Decoupling model...
# [50%] Converting to MindSpore...
# [70%] Generating tests...
# [90%] Running tests...
# [100%] Analyzing results...
# 
# ✅ Conversion successful!
# Output: models/blip_2
# 
# 📊 Test Results:
#   PyTorch tests: 15/15 ✅
#   MindSpore tests: 13/15 ⚠️
#   Consistency tests: 10/12 ⚠️
# 
# 🐛 Found 3 potential bugs!
#   - shape_mismatch: QFormer output shape inconsistent
#   - numerical_diff: Vision encoder output differs by 1e-3
#   - api_unsupported: mint.grid_sample not implemented
# 
# 📝 Bug report saved to: models/blip_2/bug_reports/report.md
```

#### 交付物
- [ ] `auto_convert.py`（命令行工具）
- [ ] 使用文档（`docs/USER_GUIDE.md`）

---

## 输出结构

### 完整的输出目录
```
models/xxx/
├── decoupling_code/              # 完全解耦的纯 PyTorch 代码（可独立运行，无 transformers 依赖）
│   ├── utils.py
│   ├── configuration_xxx.py
│   ├── modeling_xxx.py
│   └── auto_stub.py
│
├── mindspore_code/               # MindSpore 代码
│   ├── utils.py
│   ├── configuration_xxx.py
│   └── modeling_xxx.py
│
├── test_case/                    # 测试用例
│   ├── test_xxx_config.py
│   ├── test_xxx_modeling.py
│   ├── test_xxx_mindspore_config.py
│   ├── test_xxx_mindspore_modeling.py
│   └── test_pytorch_mindspore_consistency.py  # 对比测试（最重要！）
│
└── bug_reports/                  # Bug 报告（含调试流程判定）
    ├── report.md                 # 总体报告
    ├── bug_001_shape_mismatch.md
    └── test_results.json

# 项目根目录
issue_repro_examples/             # 框架问题最小复现
issue_list.md                     # 框架约束/问题登记
```

---

## 成功指标

### 短期目标（1-2 个月）
- [ ] 实现完整的 AI Agent 框架
- [ ] 成功转换 5 个不同类型的模型
- [ ] 生成的测试用例可以正确运行
- [ ] **发现至少 5 个 MindSpore 的 bug**（核心目标！）

### 中期目标（3-6 个月）
- [ ] 转换 20+ 个模型
- [ ] 测试通过率：PyTorch > 95%，MindSpore > 80%
- [ ] **发现 20+ 个 MindSpore bug**
- [ ] Bug 分类准确率 > 90%

### 长期目标（6-12 个月）
- [ ] 转换 50+ 个模型
- [ ] 完全自动化（无需人工干预）
- [ ] **为 MindSpore 社区贡献 50+ bug 报告**
- [ ] 建立 MindSpore bug 数据库

---

## 关键差异（相比之前的计划）

### 1. 唯一示例模型
- ❌ 之前：GLM4v、BLIP-2、Llama4 都作为示例
- ✅ 现在：**只有 BLIP-2 作为参考示例**
- 其他模型将在后续实时刷新（作为验证对象）

### 2. 核心目标调整
- ❌ 之前：转换代码是主要目标
- ✅ 现在：**发现 MindSpore bug 是主要目标**，转换只是手段

### 3. 测试优先级提升
- ❌ 之前：测试生成是"优先级：中"
- ✅ 现在：**测试生成是"优先级：最高"**
- 新增：Bug 识别和分析 Agent（优先级：最高）

### 4. 输出增强
- ❌ 之前：只输出代码和测试
- ✅ 现在：**增加 bug_reports/ 目录**，包含详细的 bug 报告

### 5. 验证方式
- ❌ 之前：主要验证语法和导入
- ✅ 现在：**在 MindSpore 环境运行测试，对比 PyTorch 和 MindSpore 的输出**

---

## 技术栈

### AI/LLM
- **LLM**：Claude 3.5 Sonnet（200K 上下文）
- **Agent 框架**：LangGraph
- **Tool Use**：Function Calling / MCP

### 测试和验证
- **测试框架**：pytest
- **测试标记**：pytest markers（pytorch / mindspore / consistency）
- **数值对比**：numpy / torch / mindspore
- **环境管理**：conda / docker

### 基础设施
- **知识库**：`PyTorch_MindSpore_API_MAPPING.md`
- **唯一示例**：`models/blip_2/`
- **工具集**：文件读写、命令执行、代码解析、测试运行

---

## 风险和挑战

### 技术挑战
1. **测试环境**
   - 风险：需要同时安装 PyTorch 和 MindSpore
   - 缓解：使用 Docker 容器，隔离环境

2. **数值精度**
   - 风险：浮点数精度差异可能导致误判
   - 缓解：设置合理的误差阈值，区分 bug 和正常差异

3. **Bug 分类准确性**
   - 风险：AI 可能将已知差异误判为 bug
   - 缓解：维护已知差异列表，人工审核 bug 报告

---

## 下一步行动

### 立即开始（本周）
1. [ ] 搭建 AI Agent 基础框架（LangGraph + Claude）
2. [ ] 实现 Orchestrator Agent
3. [ ] 实现工具集（AgentTools）

### 近期计划（本月）
1. [ ] 完成解耦 Agent（必须产出完全解耦、可独立运行的代码，无 transformers 依赖）
2. [ ] 完成转换 Agent
3. [ ] 测试端到端流程（转换 BLIP-2 之外的第一个模型）

### 中期计划（3 个月）
1. [ ] 完成测试生成 Agent（重点！）
2. [ ] 完成 Bug 分析 Agent（重点！）
3. [ ] 转换 10 个模型，发现首批 bug

---

## 总结

### 核心目标
🎯 **通过 AI 自动化流程，发现 MindSpore 的 bug**

### 实现路径
```
输入：PyTorch 模型
    ↓ (AI 自动化)
输出：MindSpore 代码 + 对比测试 + Bug 报告
```

### 关键特点
- ✅ **唯一参考示例**：BLIP-2
- ✅ **测试优先**：生成高质量的对比测试
- ✅ **Bug 识别**：自动分析测试结果，识别 bug
- ✅ **完全自动化**：从模型输入到 bug 报告，全程 AI 驱动
