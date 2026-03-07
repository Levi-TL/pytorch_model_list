# 项目目录结构

## 根目录

| 路径 | 说明 |
|------|------|
| `README.md` | 项目说明 |
| `PLAN_AI_DRIVEN.md` | AI 驱动转换系统设计（主设计文档） |
| `PyTorch_MindSpore_API_MAPPING.md` | API 映射规则（转换必读） |
| `issue_list.md` | MindSpore 框架约束或问题登记 |
| `design_doc.md` | 项目设计文档 |
| `TODO_LIST.md` | 待办事项 |
| `requirements_agents.txt` | Agent 系统依赖 |

## 文档 (docs/)

| 路径 | 说明 |
|------|------|
| `docs/archive/` | 历史文档（PLAN.md、PyTorch_MindSpore_API_MAPPING_v1.md、设计文档_v0.md） |
| `docs/execution/` | 执行日志与报告（EXECUTION_LOG、FINAL_REPORT、BATCH_CONVERSION_REPORT 等） |
| `docs/DIRECTORY_STRUCTURE.md` | 本目录说明 |

## 问题复现 (issue_repro_examples/)

| 路径 | 说明 |
|------|------|
| `issue_repro_examples/issue_*.py` | PyTorch vs MindSpore 最小复现示例 |
| `issue_repro_examples/README.md` | 示例说明 |

## 工具 (tools/)

| 路径 | 说明 |
|------|------|
| `tools/agents/` | AI Agent 实现 |
| `tools/main.py` | 主入口 |
| `tools/batch_convert.py` | 批量转换 |
| `tools/README.md` | 使用文档 |

## 模型 (models/)

| 路径 | 说明 |
|------|------|
| `models/blip_2/` | **唯一参考示例**（decoupling_code、mindspore_code、test_case） |
| `models/glm4v/` `models/llava_next/` 等 | 其他验证模型 |

## 已忽略（.gitignore）

- `kernel_meta/` - MindSpore 编译缓存
- `.pytest_cache/` `.pytest_report.json` - 测试缓存
- `agent_memory.json` - Agent 运行时状态
- `offload/` - 临时目录
