#!/usr/bin/env python3
"""
llava_next 完整转换脚本

执行完整的转换流程：
1. 解耦 - 从 transformers 提取 PyTorch 代码到 decoupling_code/
2. 转换 - 将 PyTorch 代码转换为 MindSpore 代码到 mindspore_code/
3. 测试生成 - 生成 PyTorch、MindSpore、一致性对比测试
4. Bug 分析 - 运行测试并生成 bug 报告
"""

import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.agents import (
    AgentTools,
    AgentMemory,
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


def main():
    workspace_root = Path(__file__).parent.parent
    workspace_root = str(workspace_root.resolve())

    # 源路径：transformers 中的 llava_next 模型
    model_source = "/data/leiwei/modelcode/transformers/src/transformers/models/llava_next"

    # 输出路径
    model_name = "llava_next"
    model_output_dir = os.path.join(workspace_root, "models", model_name)
    decouple_dir = os.path.join(model_output_dir, "decoupling_code")
    mindspore_dir = os.path.join(model_output_dir, "mindspore_code")
    test_dir = os.path.join(model_output_dir, "test_case")
    bug_report_dir = os.path.join(model_output_dir, "bug_reports")

    logger.info("=" * 80)
    logger.info("llava_next 完整转换流程")
    logger.info("=" * 80)
    logger.info(f"工作空间: {workspace_root}")
    logger.info(f"源路径: {model_source}")
    logger.info(f"输出目录: {model_output_dir}")
    logger.info("")

    if not os.path.exists(model_source):
        logger.error(f"源路径不存在: {model_source}")
        sys.exit(1)

    # 初始化
    tools = AgentTools(workspace_root=workspace_root)
    memory = AgentMemory()

    decouple_agent = DecoupleAgent(tools, memory)
    convert_agent = ConvertAgent(tools, memory)
    test_generator_agent = TestGeneratorAgent(tools, memory)
    bug_analyzer_agent = BugAnalyzerAgent(tools, memory)

    model_info = {
        "success": True,
        "model_name": model_name,
        "model_input": model_source,
        "model_type": "multimodal"
    }

    results = {}

    # ========== 阶段 1: 解耦 ==========
    logger.info("【阶段 1/4】解耦 - 从 transformers 提取 PyTorch 代码...")
    os.makedirs(decouple_dir, exist_ok=True)

    decouple_result = decouple_agent.execute({
        "model_input": model_source,
        "output_dir": decouple_dir,
        "model_info": model_info
    })

    results["decouple"] = decouple_result

    if not decouple_result["success"]:
        logger.error(f"解耦失败: {decouple_result.get('error')}")
        if decouple_result.get("validation"):
            for v in decouple_result["validation"]:
                if not v["valid"]:
                    logger.error(f"  - {v['file']}: {v['error']}")
        sys.exit(1)

    logger.info(f"  ✓ 解耦成功，生成了 {len(decouple_result['output_files'])} 个文件")
    for f in decouple_result["output_files"]:
        logger.info(f"    - {os.path.basename(f)}")

    # ========== 阶段 2: 转换 ==========
    logger.info("")
    logger.info("【阶段 2/4】转换 - PyTorch 转为 MindSpore...")
    os.makedirs(mindspore_dir, exist_ok=True)

    convert_result = convert_agent.execute({
        "input_dir": decouple_dir,
        "output_dir": mindspore_dir,
        "model_info": model_info
    })

    results["convert"] = convert_result

    if not convert_result["success"]:
        logger.error(f"转换失败: {convert_result.get('error')}")
        if convert_result.get("validation"):
            for v in convert_result["validation"]:
                if not v["valid"]:
                    logger.error(f"  - {v['file']}: {v['error']}")
        sys.exit(1)

    logger.info(f"  ✓ 转换成功，生成了 {len(convert_result['output_files'])} 个文件")
    for f in convert_result["output_files"]:
        logger.info(f"    - {os.path.basename(f)}")

    # ========== 阶段 3: 测试生成 ==========
    logger.info("")
    logger.info("【阶段 3/4】测试生成...")
    os.makedirs(test_dir, exist_ok=True)

    test_result = test_generator_agent.execute({
        "model_dir": model_output_dir,
        "decouple_dir": decouple_dir,
        "mindspore_dir": mindspore_dir,
        "output_dir": test_dir,
        "model_info": model_info
    })

    results["test"] = test_result

    if not test_result["success"]:
        logger.error("测试生成失败")
        sys.exit(1)

    logger.info(f"  ✓ 生成了 {len(test_result['test_files'])} 个测试文件")

    # ========== 阶段 4: Bug 分析 ==========
    logger.info("")
    logger.info("【阶段 4/4】运行测试并分析 Bug...")

    bug_result = bug_analyzer_agent.execute({
        "test_dir": test_dir,
        "output_dir": bug_report_dir,
        "model_info": model_info
    })

    results["bug_analysis"] = bug_result

    logger.info("")
    logger.info("=" * 80)
    logger.info("转换完成！")
    logger.info("=" * 80)
    logger.info(f"解耦代码: {decouple_dir}")
    logger.info(f"MindSpore 代码: {mindspore_dir}")
    logger.info(f"测试用例: {test_dir}")
    logger.info(f"Bug 报告: {bug_report_dir}")

    if bug_result.get("analysis"):
        summary = bug_result["analysis"]["summary"]
        logger.info(f"\nBug 分析: 发现 {summary['total_bugs']} 个 bug, "
                    f"{summary['known_differences']} 个已知差异")

    # 保存结果
    report_path = os.path.join(model_output_dir, "conversion_report.json")
    with open(report_path, 'w') as f:
        json.dump({
            "model_name": model_name,
            "decouple_success": decouple_result["success"],
            "convert_success": convert_result["success"],
            "output_files": {
                "decoupling_code": decouple_result.get("output_files", []),
                "mindspore_code": convert_result.get("output_files", []),
                "test_files": test_result.get("test_files", [])
            }
        }, f, indent=2)

    logger.info(f"\n转换报告已保存: {report_path}")


if __name__ == "__main__":
    main()
