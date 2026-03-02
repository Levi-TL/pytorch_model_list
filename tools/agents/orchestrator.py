"""AI Agent 编排器"""

import os
from typing import Dict, Any, List
from .base import BaseAgent
from .tools import AgentTools
from .memory import AgentMemory
import logging

logger = logging.getLogger(__name__)


class OrchestratorAgent(BaseAgent):
    """
    总控 Agent，负责制定计划和调度子 Agent
    
    核心职责：
    1. 分析输入模型
    2. 制定执行计划
    3. 调度子 Agent（解耦 → 转换 → 测试 → Bug识别）
    4. 监控执行进度
    5. 汇总结果
    """
    
    def __init__(self, tools: AgentTools, memory: AgentMemory):
        super().__init__(tools, memory)
        self.knowledge_base = {
            "mapping_rules": "PyTorch_MindSpore_API_MAPPING.md",
            "reference_example": "models/blip_2",  # 唯一参考示例
            "design_doc": "design_doc.md"
        }
        self.agents = {}  # 子 Agent 注册表
    
    def register_agent(self, agent_type: str, agent: BaseAgent):
        """注册子 Agent"""
        self.agents[agent_type] = agent
        self.log(f"Registered agent: {agent_type}")
    
    def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行主流程
        
        Args:
            task: {
                "model_input": "Salesforce/blip2-opt-2.7b" 或本地路径,
                "output_dir": "models/xxx"
            }
        
        Returns:
            {
                "success": True/False,
                "stages": {
                    "analyze": {...},
                    "decouple": {...},
                    "convert": {...},
                    "test": {...},
                    "bug_analysis": {...}
                },
                "summary": {...}
            }
        """
        model_input = task["model_input"]
        output_dir = task.get("output_dir", "models")
        
        self.log(f"Starting conversion for: {model_input}")
        self.memory.store("model_input", model_input, persistent=True)
        
        results = {}
        
        # 阶段 1：分析模型
        self.log("Stage 1: Analyzing model...")
        results["analyze"] = self.analyze_model(model_input)
        if not results["analyze"]["success"]:
            return {"success": False, "error": "Model analysis failed", "results": results}
        
        # 阶段 2：解耦模型
        self.log("Stage 2: Decoupling model...")
        model_name = results["analyze"]["model_name"]
        decouple_dir = os.path.join(output_dir, model_name, "decoupling_code")
        results["decouple"] = self.call_agent("decouple", {
            "model_input": model_input,
            "output_dir": decouple_dir,
            "model_info": results["analyze"]
        })
        if not results["decouple"]["success"]:
            return {"success": False, "error": "Decoupling failed", "results": results}
        
        # 阶段 3：转换为 MindSpore
        self.log("Stage 3: Converting to MindSpore...")
        mindspore_dir = os.path.join(output_dir, model_name, "mindspore_code")
        results["convert"] = self.call_agent("convert", {
            "input_dir": decouple_dir,
            "output_dir": mindspore_dir,
            "model_info": results["analyze"]
        })
        if not results["convert"]["success"]:
            return {"success": False, "error": "Conversion failed", "results": results}
        
        # 阶段 4：生成测试用例
        self.log("Stage 4: Generating test cases...")
        test_dir = os.path.join(output_dir, model_name, "test_case")
        results["test"] = self.call_agent("test_generator", {
            "model_dir": os.path.join(output_dir, model_name),
            "decouple_dir": decouple_dir,
            "mindspore_dir": mindspore_dir,
            "output_dir": test_dir,
            "model_info": results["analyze"]
        })
        if not results["test"]["success"]:
            return {"success": False, "error": "Test generation failed", "results": results}
        
        # 阶段 5：运行测试并分析 bug
        self.log("Stage 5: Running tests and analyzing bugs...")
        bug_report_dir = os.path.join(output_dir, model_name, "bug_reports")
        results["bug_analysis"] = self.call_agent("bug_analyzer", {
            "test_dir": test_dir,
            "output_dir": bug_report_dir,
            "model_info": results["analyze"]
        })
        
        # 生成摘要
        summary = self.generate_summary(results)
        
        self.log("All stages completed!")
        return {
            "success": True,
            "model_name": model_name,
            "output_dir": os.path.join(output_dir, model_name),
            "stages": results,
            "summary": summary
        }
    
    def analyze_model(self, model_input: str) -> Dict[str, Any]:
        """
        分析模型
        
        Returns:
            {
                "success": True/False,
                "model_name": "blip_2",
                "model_type": "multimodal",
                "main_classes": ["Blip2Model", "Blip2ForConditionalGeneration"],
                "dependencies": [...]
            }
        """
        # 简化版：从输入推断模型名称
        if "/" in model_input:
            # HuggingFace 格式：Salesforce/blip2-opt-2.7b
            model_name = model_input.split("/")[-1].split("-")[0]
        else:
            # 本地路径或简单名称
            model_name = os.path.basename(model_input.rstrip("/"))
        
        self.log(f"Detected model name: {model_name}")
        
        return {
            "success": True,
            "model_name": model_name,
            "model_input": model_input,
            "model_type": "unknown"  # 将由子 Agent 详细分析
        }
    
    def call_agent(self, agent_type: str, task: Dict[str, Any]) -> Dict[str, Any]:
        """调用子 Agent"""
        if agent_type not in self.agents:
            self.log(f"Agent {agent_type} not registered, skipping...", "warning")
            return {"success": False, "error": f"Agent {agent_type} not found"}
        
        agent = self.agents[agent_type]
        self.log(f"Calling agent: {agent_type}")
        
        try:
            result = agent.execute(task)
            return result
        except Exception as e:
            self.log(f"Agent {agent_type} failed: {e}", "error")
            return {"success": False, "error": str(e)}
    
    def generate_summary(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """生成执行摘要"""
        summary = {
            "stages_completed": len([r for r in results.values() if r.get("success", False)]),
            "stages_total": len(results),
            "files_generated": [],
            "bugs_found": 0,
            "test_results": {}
        }
        
        # 收集生成的文件
        if "decouple" in results and results["decouple"]["success"]:
            summary["files_generated"].extend(results["decouple"].get("output_files", []))
        if "convert" in results and results["convert"]["success"]:
            summary["files_generated"].extend(results["convert"].get("output_files", []))
        if "test" in results and results["test"]["success"]:
            summary["files_generated"].extend(results["test"].get("test_files", []))
        
        # 收集 bug 信息
        if "bug_analysis" in results and results["bug_analysis"]["success"]:
            analysis = results["bug_analysis"].get("analysis", {})
            summary["bugs_found"] = len(analysis.get("bugs", []))
            summary["test_results"] = {
                "pytorch": results["bug_analysis"].get("pytorch_results", {}),
                "mindspore": results["bug_analysis"].get("mindspore_results", {}),
                "consistency": results["bug_analysis"].get("consistency_results", {})
            }
        
        return summary
