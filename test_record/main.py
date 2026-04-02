#!/usr/bin/env python3
"""AI 驱动的 PyTorch 到 MindSpore 自动转换系统 - 主入口"""

import os
import sys
import argparse
import logging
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

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def setup_agents(workspace_root: str):
    """初始化所有 Agent"""
    logger.info("Initializing AI Agent system...")
    
    # 创建工具集和记忆系统
    tools = AgentTools(workspace_root=workspace_root)
    memory = AgentMemory()
    
    # 创建 Orchestrator Agent
    orchestrator = OrchestratorAgent(tools, memory)
    
    # 创建并注册子 Agent
    decouple_agent = DecoupleAgent(tools, memory)
    convert_agent = ConvertAgent(tools, memory)
    test_generator_agent = TestGeneratorAgent(tools, memory)
    bug_analyzer_agent = BugAnalyzerAgent(tools, memory)
    
    orchestrator.register_agent("decouple", decouple_agent)
    orchestrator.register_agent("convert", convert_agent)
    orchestrator.register_agent("test_generator", test_generator_agent)
    orchestrator.register_agent("bug_analyzer", bug_analyzer_agent)
    
    logger.info("All agents initialized successfully!")
    
    return orchestrator, memory


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="AI 驱动的 PyTorch 到 MindSpore 自动转换系统"
    )
    parser.add_argument(
        "model_input",
        type=str,
        help="模型输入（HuggingFace 模型名或本地路径）"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="models",
        help="输出目录（默认: models）"
    )
    parser.add_argument(
        "--workspace",
        type=str,
        default=None,
        help="工作空间根目录（默认: 当前目录）"
    )
    parser.add_argument(
        "--save-memory",
        type=str,
        default=None,
        help="保存 Agent 记忆到文件"
    )
    
    args = parser.parse_args()
    
    # 确定工作空间
    workspace_root = args.workspace or os.getcwd()
    logger.info(f"Workspace: {workspace_root}")
    
    # 初始化 Agent 系统
    orchestrator, memory = setup_agents(workspace_root)
    
    # 执行转换任务
    logger.info(f"Starting conversion for: {args.model_input}")
    logger.info("=" * 80)
    
    task = {
        "model_input": args.model_input,
        "output_dir": args.output_dir
    }
    
    try:
        result = orchestrator.execute(task)
        
        # 输出结果
        logger.info("=" * 80)
        logger.info("Conversion completed!")
        logger.info(f"Success: {result['success']}")
        
        if result["success"]:
            logger.info(f"Model name: {result['model_name']}")
            logger.info(f"Output directory: {result['output_dir']}")
            
            # 输出各阶段结果
            summary = result["summary"]
            logger.info(f"\nSummary:")
            logger.info(f"  - Stages completed: {summary['stages_completed']}/{summary['stages_total']}")
            logger.info(f"  - Files generated: {len(summary['files_generated'])}")
            logger.info(f"  - Bugs found: {summary['bugs_found']}")
            
            # 输出测试结果
            if "test_results" in summary:
                test_results = summary["test_results"]
                logger.info(f"\nTest Results:")
                if "pytorch" in test_results:
                    pt = test_results["pytorch"]
                    logger.info(f"  - PyTorch: {pt.get('passed', 0)} passed, {pt.get('failed', 0)} failed")
                if "mindspore" in test_results:
                    ms = test_results["mindspore"]
                    logger.info(f"  - MindSpore: {ms.get('passed', 0)} passed, {ms.get('failed', 0)} failed")
                if "consistency" in test_results:
                    cons = test_results["consistency"]
                    logger.info(f"  - Consistency: {cons.get('passed', 0)} passed, {cons.get('failed', 0)} failed")
            
            # 输出 bug 报告路径
            if "bug_analysis" in result["stages"]:
                bug_analysis = result["stages"]["bug_analysis"]
                if "report_path" in bug_analysis:
                    logger.info(f"\nBug Report: {bug_analysis['report_path']}")
        else:
            logger.error(f"Error: {result.get('error', 'Unknown error')}")
            return 1
        
        # 保存记忆
        if args.save_memory:
            memory.save_to_file(args.save_memory)
            logger.info(f"Agent memory saved to: {args.save_memory}")
        
        return 0
    
    except Exception as e:
        logger.error(f"Fatal error: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
