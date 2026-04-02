#!/usr/bin/env python3
"""批量转换 transformers 下所有模型：解耦 → 转换 → 测试生成 → 验证

用法:
  python tools/batch_convert_all_models.py                    # 处理所有模型
  python tools/batch_convert_all_models.py --start afmoe      # 从指定模型开始
  python tools/batch_convert_all_models.py --limit 5          # 仅处理前 5 个
"""

import os
import sys
import json
import time
import argparse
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

TRANSFORMERS_MODELS = "/home/leiwei/leiwei/modelcode/transformers/src/transformers/models"
OUTPUT_DIR = Path(__file__).parent.parent / "models"

SKIP_DIRS = {"auto", "deprecated", "__init__.py"}


def get_all_model_dirs() -> list[str]:
    """获取所有模型目录名（排除 auto、deprecated 等）"""
    if not os.path.isdir(TRANSFORMERS_MODELS):
        return []
    dirs = []
    for name in sorted(os.listdir(TRANSFORMERS_MODELS)):
        if name in SKIP_DIRS or name.startswith("_"):
            continue
        path = os.path.join(TRANSFORMERS_MODELS, name)
        if os.path.isdir(path):
            # 需有 modeling_*.py 或 configuration_*.py
            has_modeling = any(f.startswith("modeling_") and f.endswith(".py") for f in os.listdir(path))
            has_config = any(f.startswith("configuration_") and f.endswith(".py") for f in os.listdir(path))
            if has_modeling or has_config:
                dirs.append(name)
    return dirs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=str, default=None, help="从该模型开始（包含）")
    parser.add_argument("--limit", type=int, default=None, help="最多处理 N 个模型")
    parser.add_argument("--report", type=str, default=None, help="报告输出路径")
    args = parser.parse_args()

    all_models = get_all_model_dirs()
    logger.info(f"发现 {len(all_models)} 个模型目录")

    if args.start:
        try:
            idx = all_models.index(args.start)
            all_models = all_models[idx:]
        except ValueError:
            logger.warning(f"未找到 --start={args.start}，从首个开始")
    if args.limit:
        all_models = all_models[: args.limit]

    orchestrator, _ = setup_agents(str(OUTPUT_DIR.parent))
    results = []
    total_start = time.time()

    for i, model_name in enumerate(all_models):
        model_path = os.path.join(TRANSFORMERS_MODELS, model_name)
        logger.info(f"\n[{i+1}/{len(all_models)}] 开始: {model_name}")

        start = time.time()
        try:
            result = orchestrator.execute({
                "model_input": model_path,
                "output_dir": str(OUTPUT_DIR),
            })
            elapsed = time.time() - start

            if result.get("success"):
                summary = result.get("summary", {})
                results.append({
                    "model": model_name,
                    "success": True,
                    "elapsed": round(elapsed, 2),
                    "bugs": summary.get("bugs_found", 0),
                })
                logger.info(f"  [OK] {model_name} 完成, {elapsed:.1f}s")
            else:
                results.append({
                    "model": model_name,
                    "success": False,
                    "error": result.get("error", "unknown"),
                    "elapsed": round(elapsed, 2),
                })
                logger.error(f"  [FAIL] {model_name}: {result.get('error')}")
        except Exception as e:
            elapsed = time.time() - start
            results.append({
                "model": model_name,
                "success": False,
                "error": str(e),
                "elapsed": round(elapsed, 2),
            })
            logger.exception(f"  [EXC] {model_name}: {e}")

    total_elapsed = time.time() - total_start
    ok = sum(1 for r in results if r["success"])
    report = {
        "total": len(results),
        "success": ok,
        "failed": len(results) - ok,
        "total_elapsed_sec": round(total_elapsed, 2),
        "results": results,
    }

    report_path = args.report or (OUTPUT_DIR / "BATCH_ALL_REPORT.json")
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"\n批量完成: 成功 {ok}/{len(results)}, 总耗时 {total_elapsed:.1f}s")
    logger.info(f"报告: {report_path}")


def setup_agents(workspace_root: str):
    tools = AgentTools(workspace_root=workspace_root)
    memory = AgentMemory()
    orchestrator = OrchestratorAgent(tools, memory)
    orchestrator.register_agent("decouple", DecoupleAgent(tools, memory))
    orchestrator.register_agent("convert", ConvertAgent(tools, memory))
    orchestrator.register_agent("test_generator", TestGeneratorAgent(tools, memory))
    orchestrator.register_agent("bug_analyzer", BugAnalyzerAgent(tools, memory))
    return orchestrator, memory


if __name__ == "__main__":
    main()
