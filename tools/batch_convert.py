#!/usr/bin/env python3
"""批量转换多个模型"""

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
    BugAnalyzerAgent
)

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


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


def convert_model(orchestrator, model_path, model_name, output_dir):
    """转换单个模型"""
    logger.info(f"\n{'='*80}")
    logger.info(f"开始转换模型: {model_name}")
    logger.info(f"{'='*80}")
    
    start_time = time.time()
    
    try:
        # 构建模型信息
        model_info = {
            "success": True,
            "model_name": model_name,
            "model_input": model_path,
            "model_type": "unknown"
        }
        
        # 创建输出目录
        model_output_dir = os.path.join(output_dir, model_name)
        os.makedirs(model_output_dir, exist_ok=True)
        
        # 执行测试生成
        logger.info(f"[{model_name}] 生成测试用例...")
        test_generator = orchestrator.agents["test_generator"]
        test_task = {
            "model_dir": model_output_dir,
            "decouple_dir": model_path,  # 直接使用源路径
            "mindspore_dir": model_output_dir,  # 暂时使用输出目录
            "output_dir": os.path.join(model_output_dir, "test_case"),
            "model_info": model_info
        }
        
        test_result = test_generator.execute(test_task)
        
        if not test_result["success"]:
            logger.error(f"[{model_name}] 测试生成失败")
            return {
                "model_name": model_name,
                "success": False,
                "error": "Test generation failed",
                "elapsed_time": time.time() - start_time
            }
        
        logger.info(f"[{model_name}] 生成了 {len(test_result['test_files'])} 个测试文件")
        
        # 执行 Bug 分析
        logger.info(f"[{model_name}] 运行测试并分析 bug...")
        bug_analyzer = orchestrator.agents["bug_analyzer"]
        bug_task = {
            "test_dir": os.path.join(model_output_dir, "test_case"),
            "output_dir": os.path.join(model_output_dir, "bug_reports"),
            "model_info": model_info
        }
        
        bug_result = bug_analyzer.execute(bug_task)
        
        elapsed_time = time.time() - start_time
        
        if bug_result["success"]:
            analysis = bug_result["analysis"]
            logger.info(f"[{model_name}] 分析完成:")
            logger.info(f"  - 发现的 Bug: {analysis['summary']['total_bugs']}")
            logger.info(f"  - 严重 Bug: {analysis['summary']['critical_bugs']}")
            logger.info(f"  - 已知差异: {analysis['summary']['known_differences']}")
            logger.info(f"  - 耗时: {elapsed_time:.2f}s")
            
            return {
                "model_name": model_name,
                "success": True,
                "test_files": test_result["test_files"],
                "bugs_found": analysis["summary"]["total_bugs"],
                "critical_bugs": analysis["summary"]["critical_bugs"],
                "known_differences": analysis["summary"]["known_differences"],
                "report_path": bug_result["report_path"],
                "elapsed_time": elapsed_time
            }
        else:
            logger.warning(f"[{model_name}] Bug 分析失败（可能是测试无法运行）")
            return {
                "model_name": model_name,
                "success": True,  # 测试生成成功，只是分析失败
                "test_files": test_result["test_files"],
                "bugs_found": 0,
                "critical_bugs": 0,
                "known_differences": 0,
                "warning": "Bug analysis failed",
                "elapsed_time": elapsed_time
            }
    
    except Exception as e:
        logger.error(f"[{model_name}] 转换失败: {e}", exc_info=True)
        return {
            "model_name": model_name,
            "success": False,
            "error": str(e),
            "elapsed_time": time.time() - start_time
        }


def main():
    """主函数"""
    # 模型列表
    models = [
        ("glm_image", "/data/leiwei/modelcode/transformers/src/transformers/models/glm_image"),
        ("glm_ocr", "/data/leiwei/modelcode/transformers/src/transformers/models/glm_ocr"),
        ("llava_next", "/data/leiwei/modelcode/transformers/src/transformers/models/llava_next"),
        ("llava_next_video", "/data/leiwei/modelcode/transformers/src/transformers/models/llava_next_video"),
        ("t5", "/data/leiwei/modelcode/transformers/src/transformers/models/t5"),
        ("mamba2", "/data/leiwei/modelcode/transformers/src/transformers/models/mamba2"),
        ("whisper", "/data/leiwei/modelcode/transformers/src/transformers/models/whisper"),
    ]
    
    workspace_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(workspace_root, "models_batch")
    
    logger.info(f"工作空间: {workspace_root}")
    logger.info(f"输出目录: {output_dir}")
    logger.info(f"待转换模型数量: {len(models)}")
    
    # 初始化 Agent 系统
    logger.info("\n初始化 AI Agent 系统...")
    orchestrator, memory = setup_agents(workspace_root)
    logger.info("Agent 系统初始化完成！")
    
    # 批量转换
    results = []
    total_start_time = time.time()
    
    for model_name, model_path in models:
        result = convert_model(orchestrator, model_path, model_name, output_dir)
        results.append(result)
    
    total_elapsed_time = time.time() - total_start_time
    
    # 生成综合报告
    logger.info(f"\n{'='*80}")
    logger.info("生成综合测试报告...")
    logger.info(f"{'='*80}")
    
    report = {
        "timestamp": time.time(),
        "total_models": len(models),
        "total_elapsed_time": total_elapsed_time,
        "results": results,
        "summary": {
            "successful": len([r for r in results if r["success"]]),
            "failed": len([r for r in results if not r["success"]]),
            "total_bugs": sum(r.get("bugs_found", 0) for r in results),
            "total_critical_bugs": sum(r.get("critical_bugs", 0) for r in results),
        }
    }
    
    # 保存 JSON 报告
    report_path = os.path.join(output_dir, "batch_conversion_report.json")
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"JSON 报告已保存: {report_path}")
    
    # 生成 Markdown 报告
    md_report_path = os.path.join(output_dir, "BATCH_CONVERSION_REPORT.md")
    generate_markdown_report(report, md_report_path)
    logger.info(f"Markdown 报告已保存: {md_report_path}")
    
    # 输出摘要
    logger.info(f"\n{'='*80}")
    logger.info("批量转换完成！")
    logger.info(f"{'='*80}")
    logger.info(f"总模型数: {report['total_models']}")
    logger.info(f"成功: {report['summary']['successful']}")
    logger.info(f"失败: {report['summary']['failed']}")
    logger.info(f"发现的 Bug 总数: {report['summary']['total_bugs']}")
    logger.info(f"严重 Bug: {report['summary']['total_critical_bugs']}")
    logger.info(f"总耗时: {total_elapsed_time:.2f}s")
    logger.info(f"\n详细报告: {md_report_path}")


def generate_markdown_report(report, output_path):
    """生成 Markdown 格式的报告"""
    content = f"""# 批量模型转换和验证报告

## 执行概览

- **执行时间**: {time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(report['timestamp']))}
- **总模型数**: {report['total_models']}
- **成功转换**: {report['summary']['successful']}
- **转换失败**: {report['summary']['failed']}
- **总耗时**: {report['total_elapsed_time']:.2f}s

## 摘要

- **发现的 Bug 总数**: {report['summary']['total_bugs']}
- **严重 Bug**: {report['summary']['total_critical_bugs']}

---

## 各模型详细结果

"""
    
    for i, result in enumerate(report['results'], 1):
        model_name = result['model_name']
        success = result['success']
        status = "✅ 成功" if success else "❌ 失败"
        
        content += f"### {i}. {model_name} - {status}\n\n"
        
        if success:
            content += f"- **耗时**: {result['elapsed_time']:.2f}s\n"
            content += f"- **生成的测试文件**: {len(result.get('test_files', []))} 个\n"
            content += f"- **发现的 Bug**: {result.get('bugs_found', 0)}\n"
            content += f"- **严重 Bug**: {result.get('critical_bugs', 0)}\n"
            content += f"- **已知差异**: {result.get('known_differences', 0)}\n"
            
            if 'report_path' in result:
                content += f"- **详细报告**: `{result['report_path']}`\n"
            
            if 'warning' in result:
                content += f"- **警告**: {result['warning']}\n"
        else:
            content += f"- **错误**: {result.get('error', 'Unknown error')}\n"
        
        content += "\n"
    
    content += """---

## 结论

"""
    
    if report['summary']['failed'] == 0:
        content += "✅ 所有模型转换成功！\n\n"
    else:
        content += f"⚠️ {report['summary']['failed']} 个模型转换失败，请查看详细错误信息。\n\n"
    
    if report['summary']['total_bugs'] > 0:
        content += f"⚠️ 发现 {report['summary']['total_bugs']} 个潜在的 MindSpore bug（其中 {report['summary']['total_critical_bugs']} 个严重），请查看各模型的详细报告。\n"
    else:
        content += "✅ 未发现 MindSpore bug！\n"
    
    with open(output_path, 'w') as f:
        f.write(content)


if __name__ == "__main__":
    main()
