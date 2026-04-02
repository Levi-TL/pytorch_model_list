# AI 驱动的 PyTorch 到 MindSpore 自动转换系统

## 概述

这是一个基于 AI Agent 的自动化系统，能够将 PyTorch 模型自动转换为 MindSpore 模型，并通过对比测试识别 MindSpore 的 bug。

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    Orchestrator Agent                        │
│                    (总控调度器)                               │
└─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌──────────────┐   ┌──────────────┐   ┌──────────────┐
│  Decouple    │   │   Convert    │   │     Test     │
│    Agent     │──▶│    Agent     │──▶│  Generator   │
│  (解耦模型)   │   │  (转换代码)   │   │    Agent     │
└──────────────┘   └──────────────┘   │  (生成测试)   │
                                      └──────────────┘
                                             │
                                             ▼
                                      ┌──────────────┐
                                      │ Bug Analyzer │
                                      │    Agent     │
                                      │ (识别 bug)    │
                                      └──────────────┘
```

## 核心组件

### 1. AgentTools (工具集)
- 文件操作：读写、列表、检查
- 代码分析：AST 解析、语法检查
- 命令执行：shell 命令、代码搜索
- 测试执行：pytest 运行、结果解析
- 数值对比：张量对比、精度验证

### 2. AgentMemory (记忆系统)
- 短期记忆：当前任务的临时信息
- 长期记忆：跨任务的持久信息
- 操作历史：所有操作的记录

### 3. OrchestratorAgent (总控 Agent)
- 分析输入模型
- 制定执行计划
- 调度子 Agent
- 监控执行进度
- 汇总结果

### 4. DecoupleAgent (解耦 Agent)
- 从 transformers 库中提取模型代码
- 移除框架依赖
- 修复导入路径
- 验证代码语法

### 5. ConvertAgent (转换 Agent)
- 按照转换顺序处理文件（utils → configuration → modeling）
- 应用 API 映射规则
- 修复导入路径
- 验证转换结果

### 6. TestGeneratorAgent (测试生成 Agent)
- 生成 PyTorch 测试用例
- 生成 MindSpore 测试用例
- 生成一致性对比测试（核心！）
- 确保测试覆盖：shape、dtype、数值一致性

### 7. BugAnalyzerAgent (Bug 识别和分析 Agent)
- 运行 PyTorch 测试（基线）
- 运行 MindSpore 测试
- 运行一致性对比测试
- 分析失败原因
- 生成详细的 bug 报告

## 使用方法

### 方式 1：使用主程序

```bash
# 基本用法
python tools/main.py <model_input> [--output-dir models] [--workspace .]

# 示例：从 HuggingFace 下载并转换
python tools/main.py Salesforce/blip2-opt-2.7b --output-dir models

# 示例：使用本地模型
python tools/main.py models/blip_2 --output-dir models

# 保存 Agent 记忆
python tools/main.py models/blip_2 --save-memory agent_memory.json
```

### 方式 2：使用测试脚本

```bash
# 运行系统测试（使用 BLIP-2 作为示例）
python tools/test_system.py
```

### 方式 3：编程方式

```python
from tools.agents import (
    AgentTools,
    AgentMemory,
    OrchestratorAgent,
    DecoupleAgent,
    ConvertAgent,
    TestGeneratorAgent,
    BugAnalyzerAgent
)

# 初始化
tools = AgentTools(workspace_root="/path/to/workspace")
memory = AgentMemory()
orchestrator = OrchestratorAgent(tools, memory)

# 注册子 Agent
orchestrator.register_agent("decouple", DecoupleAgent(tools, memory))
orchestrator.register_agent("convert", ConvertAgent(tools, memory))
orchestrator.register_agent("test_generator", TestGeneratorAgent(tools, memory))
orchestrator.register_agent("bug_analyzer", BugAnalyzerAgent(tools, memory))

# 执行任务
task = {
    "model_input": "Salesforce/blip2-opt-2.7b",
    "output_dir": "models"
}
result = orchestrator.execute(task)

# 查看结果
print(f"Success: {result['success']}")
print(f"Bugs found: {result['summary']['bugs_found']}")
```

## 输出结构

```
models/
└── <model_name>/
    ├── decoupling_code/          # 解耦后的 PyTorch 代码
    │   ├── modeling_*.py
    │   ├── configuration_*.py
    │   └── utils.py
    ├── mindspore_code/           # 转换后的 MindSpore 代码
    │   ├── modeling_*.py
    │   ├── configuration_*.py
    │   └── utils.py
    ├── test_case/                # 测试用例
    │   ├── test_pytorch_*.py
    │   ├── test_mindspore_*.py
    │   └── test_pytorch_mindspore_consistency.py
    └── bug_reports/              # Bug 报告
        ├── report.md             # 主报告
        ├── bug_001_*.md          # 详细 bug 报告
        └── test_results.json     # JSON 格式的测试结果
```

## 依赖安装

```bash
# 安装 AI Agent 依赖
pip install -r requirements_agents.txt

# 或手动安装
pip install langchain langgraph langchain-anthropic anthropic pytest pytest-json-report numpy
```

## 测试结果示例

### 成功案例（BLIP-2）

```
INFO: All agents registered!
INFO: Starting test with BLIP-2 model...
INFO: TestGeneratorAgent result: True
INFO: Generated test files: 3
INFO:   - models/blip_2/test_case_generated/test_pytorch_blip_2.py
INFO:   - models/blip_2/test_case_generated/test_mindspore_blip_2.py
INFO:   - models/blip_2/test_case_generated/test_pytorch_mindspore_consistency.py
INFO: BugAnalyzerAgent result: True
INFO: Analysis Summary:
INFO:   - Total bugs: 0
INFO:   - Critical bugs: 0
INFO:   - Known differences: 0
INFO:   - Conversion errors: 0
INFO: Bug report: models/blip_2/bug_reports_generated/report.md
```

## 核心特性

1. **自动化流程**：从模型输入到 bug 报告，全程自动化
2. **智能分析**：自动识别 MindSpore bug vs 已知差异 vs 转换错误
3. **高质量测试**：生成覆盖 shape、dtype、数值一致性的测试用例
4. **详细报告**：生成结构化的 bug 报告，包含复现步骤和修复建议
5. **可扩展性**：基于 Agent 架构，易于添加新功能

## 下一步计划

1. 集成 LangGraph 实现更复杂的 Agent 工作流
2. 添加自我修复能力（Agent 自动修复转换错误）
3. 支持更多模型类型（NLP、CV、多模态）
4. 优化测试用例生成（更全面的覆盖）
5. 集成 MindSpore 官方 bug 跟踪系统

## 许可证

本项目遵循项目根目录的许可证。
