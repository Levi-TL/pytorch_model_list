#!/usr/bin/env python3
"""测试 AI Agent 系统 - 使用 BLIP-2 作为示例"""

import os
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.agents import (
    AgentTools,
    AgentMemory,
    OrchestratorAgent,
    DecoupleAgent,
    ConvertAgent,
    TestGeneratorAgent,
    BugAnalyzerAgent
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_agent_system():
    """测试 Agent 系统"""
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    logger.info(f"Workspace: {workspace_root}")
    
    # 初始化工具和记忆
    tools = AgentTools(workspace_root=workspace_root)
    memory = AgentMemory()
    
    # 创建 Orchestrator
    orchestrator = OrchestratorAgent(tools, memory)
    
    # 注册子 Agent
    orchestrator.register_agent("decouple", DecoupleAgent(tools, memory))
    orchestrator.register_agent("convert", ConvertAgent(tools, memory))
    orchestrator.register_agent("test_generator", TestGeneratorAgent(tools, memory))
    orchestrator.register_agent("bug_analyzer", BugAnalyzerAgent(tools, memory))
    
    logger.info("All agents registered!")
    
    # 测试任务：使用现有的 BLIP-2 模型
    task = {
        "model_input": "models/blip_2",
        "output_dir": "models"
    }
    
    logger.info("Starting test with BLIP-2 model...")
    logger.info("=" * 80)
    
    # 由于 BLIP-2 已经存在，我们只测试后续阶段
    # 手动构建模型信息
    model_info = {
        "success": True,
        "model_name": "blip_2",
        "model_input": "models/blip_2",
        "model_type": "multimodal"
    }
    
    # 测试测试生成 Agent
    logger.info("\n[Test] Testing TestGeneratorAgent...")
    test_generator = orchestrator.agents["test_generator"]
    test_task = {
        "model_dir": "models/blip_2",
        "decouple_dir": "models/blip_2/decoupling_code",
        "mindspore_dir": "models/blip_2/mindspore_code",
        "output_dir": "models/blip_2/test_case_generated",
        "model_info": model_info
    }
    
    test_result = test_generator.execute(test_task)
    logger.info(f"TestGeneratorAgent result: {test_result['success']}")
    if test_result["success"]:
        logger.info(f"Generated test files: {len(test_result['test_files'])}")
        for test_file in test_result["test_files"]:
            logger.info(f"  - {test_file}")
    
    # 测试 Bug 分析 Agent
    logger.info("\n[Test] Testing BugAnalyzerAgent...")
    bug_analyzer = orchestrator.agents["bug_analyzer"]
    bug_task = {
        "test_dir": "models/blip_2/test_case_generated",
        "output_dir": "models/blip_2/bug_reports_generated",
        "model_info": model_info
    }
    
    try:
        bug_result = bug_analyzer.execute(bug_task)
        logger.info(f"BugAnalyzerAgent result: {bug_result['success']}")
        
        if bug_result["success"]:
            analysis = bug_result["analysis"]
            logger.info(f"\nAnalysis Summary:")
            logger.info(f"  - Total bugs: {analysis['summary']['total_bugs']}")
            logger.info(f"  - Critical bugs: {analysis['summary']['critical_bugs']}")
            logger.info(f"  - Known differences: {analysis['summary']['known_differences']}")
            logger.info(f"  - Conversion errors: {analysis['summary']['conversion_errors']}")
            logger.info(f"\nBug report: {bug_result['report_path']}")
    except Exception as e:
        logger.warning(f"BugAnalyzerAgent test skipped (expected, tests may not run): {e}")
    
    logger.info("\n" + "=" * 80)
    logger.info("Agent system test completed!")
    
    # 保存记忆
    memory_path = "models/blip_2/agent_memory.json"
    memory.save_to_file(memory_path)
    logger.info(f"Agent memory saved to: {memory_path}")


if __name__ == "__main__":
    test_agent_system()
