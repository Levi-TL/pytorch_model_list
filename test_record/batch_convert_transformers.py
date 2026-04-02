#!/usr/bin/env python3
"""从 transformers 源码目录批量转换并验证模型"""

import os
import sys
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from tools.agents import (
    AgentTools,
    AgentMemory,
    OrchestratorAgent,
    DecoupleAgent,
    ConvertAgent,
    TestGeneratorAgent,
    BugAnalyzerAgent,
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# transformers 源码目录
TRANSFORMERS_MODELS = "/home/leiwei/leiwei/modelcode/transformers/src/transformers/models"

# 待转换模型列表
MODELS = [
    ("glm_image", "glm_image"),
    ("glm_ocr", "glm_ocr"),
    ("llava_next", "llava_next"),
    ("llava_next_video", "llava_next_video"),
    ("mamba", "mamba"),
    ("t5", "t5"),
    ("whisper", "whisper"),
]


def setup_agents(workspace_root: str):
    """初始化 Agent 系统"""
    tools = AgentTools(workspace_root=workspace_root)
    memory = AgentMemory()
    orchestrator = OrchestratorAgent(tools, memory)
    orchestrator.register_agent("decouple", DecoupleAgent(tools, memory))
    orchestrator.register_agent("convert", ConvertAgent(tools, memory))
    orchestrator.register_agent("test_generator", TestGeneratorAgent(tools, memory))
    orchestrator.register_agent("bug_analyzer", BugAnalyzerAgent(tools, memory))
    return orchestrator, memory


def main():
    workspace_root = Path(__file__).parent.parent
    output_dir = workspace_root / "models"

    logger.info(f"工作空间: {workspace_root}")
    logger.info(f"transformers 模型目录: {TRANSFORMERS_MODELS}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"待转换模型: {[m[0] for m in MODELS]}")

    orchestrator, memory = setup_agents(str(workspace_root))

    results = []
    total_start = time.time()

    for model_name, dir_name in MODELS:
        model_path = os.path.join(TRANSFORMERS_MODELS, dir_name)
        if not os.path.isdir(model_path):
            logger.warning(f"[{model_name}] 跳过: 路径不存在 {model_path}")
            results.append({
                "model_name": model_name,
                "success": False,
                "error": f"Path not found: {model_path}",
                "elapsed_time": 0,
            })
            continue

        logger.info(f"\n{'='*80}")
        logger.info(f"开始转换: {model_name}")
        logger.info(f"{'='*80}")

        start = time.time()
        try:
            result = orchestrator.execute({
                "model_input": model_path,
                "output_dir": str(output_dir),
            })
            elapsed = time.time() - start

            if result["success"]:
                summary = result.get("summary", {})
                results.append({
                    "model_name": model_name,
                    "success": True,
                    "bugs_found": summary.get("bugs_found", 0),
                    "critical_bugs": summary.get("critical_bugs", 0),
                    "report_path": result.get("stages", {}).get("bug_analysis", {}).get("report_path"),
                    "elapsed_time": elapsed,
                })
                logger.info(f"[{model_name}] 完成, 耗时 {elapsed:.2f}s, Bug: {summary.get('bugs_found', 0)}")
            else:
                results.append({
                    "model_name": model_name,
                    "success": False,
                    "error": result.get("error", "Unknown"),
                    "elapsed_time": elapsed,
                })
                logger.error(f"[{model_name}] 失败: {result.get('error')}")
        except Exception as e:
            elapsed = time.time() - start
            logger.exception(f"[{model_name}] 异常: {e}")
            results.append({
                "model_name": model_name,
                "success": False,
                "error": str(e),
                "elapsed_time": elapsed,
            })

    total_elapsed = time.time() - total_start

    report = {
        "timestamp": time.time(),
        "total_models": len(MODELS),
        "total_elapsed_time": total_elapsed,
        "results": results,
        "summary": {
            "successful": sum(1 for r in results if r["success"]),
            "failed": sum(1 for r in results if not r["success"]),
            "total_bugs": sum(r.get("bugs_found", 0) for r in results),
            "total_critical_bugs": sum(r.get("critical_bugs", 0) for r in results),
        },
    }

    report_path = output_dir / "BATCH_CONVERSION_REPORT.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"\n{'='*80}")
    logger.info("批量转换完成")
    logger.info(f"{'='*80}")
    logger.info(f"成功: {report['summary']['successful']}/{len(MODELS)}")
    logger.info(f"失败: {report['summary']['failed']}")
    logger.info(f"发现 Bug: {report['summary']['total_bugs']} (严重: {report['summary']['total_critical_bugs']})")
    logger.info(f"总耗时: {total_elapsed:.2f}s")
    logger.info(f"报告: {report_path}")


if __name__ == "__main__":
    main()
