"""Bug 识别和分析 Agent - 运行测试并识别 MindSpore bug"""

import os
import json
import time
from typing import Dict, Any, List
from .base import BaseAgent


class BugAnalyzerAgent(BaseAgent):
    """
    Bug 识别和分析 Agent：运行测试并识别 MindSpore bug
    
    核心职责：
    1. 运行 PyTorch 测试（基线）
    2. 运行 MindSpore 测试
    3. 运行一致性对比测试（最重要！）
    4. 分析失败原因：MindSpore 框架约束/bug vs 转换问题
    5. 遵循问题定位调试流程（PLAN_AI_DRIVEN.md）
    6. 生成 bug 报告；框架问题→issue_list.md，转换问题→补充映射规则
    """
    
    def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行 bug 分析任务
        
        Args:
            task: {
                "test_dir": "models/xxx/test_case",
                "output_dir": "models/xxx/bug_reports",
                "model_info": {...}
            }
        
        Returns:
            {
                "success": True/False,
                "analysis": {
                    "bugs": [...],
                    "known_differences": [...],
                    "conversion_errors": [...]
                },
                "report_path": "..."
            }
        """
        test_dir = task["test_dir"]
        output_dir = task["output_dir"]
        model_info = task.get("model_info", {})
        
        self.log("Starting bug analysis...")
        
        # 步骤 1：运行 PyTorch 测试（基线）
        self.log("Running PyTorch tests...")
        pytorch_results = self._run_pytorch_tests(test_dir)
        
        # 步骤 2：运行 MindSpore 测试
        self.log("Running MindSpore tests...")
        mindspore_results = self._run_mindspore_tests(test_dir)
        
        # 步骤 3：运行一致性对比测试（核心！）
        self.log("Running consistency tests...")
        consistency_results = self._run_consistency_tests(test_dir)
        
        # 步骤 4：分析测试结果，并判定问题类型（框架约束/bug vs 转换问题）
        self.log("Analyzing test results...")
        analysis = self._analyze_results(pytorch_results, mindspore_results, consistency_results)

        # 步骤 4b：应用调试流程判定（见 PLAN_AI_DRIVEN 问题定位调试流程）
        analysis = self._apply_debugging_workflow(analysis, task)
        
        # 步骤 5：生成 bug 报告
        self.log("Generating bug reports...")
        report_path = self._generate_bug_reports(analysis, output_dir, model_info)
        
        return {
            "success": True,
            "pytorch_results": pytorch_results,
            "mindspore_results": mindspore_results,
            "consistency_results": consistency_results,
            "analysis": analysis,
            "report_path": report_path
        }
    
    def _run_pytorch_tests(self, test_dir: str) -> Dict[str, Any]:
        """运行 PyTorch 测试"""
        result = self.tools.run_pytest(test_dir, markers="pytorch", verbose=True)
        return result
    
    def _run_mindspore_tests(self, test_dir: str) -> Dict[str, Any]:
        """运行 MindSpore 测试"""
        result = self.tools.run_pytest(test_dir, markers="mindspore", verbose=True)
        return result
    
    def _run_consistency_tests(self, test_dir: str) -> Dict[str, Any]:
        """运行一致性对比测试（最重要！）"""
        result = self.tools.run_pytest(test_dir, markers="consistency", verbose=True)
        return result
    
    def _analyze_results(
        self, 
        pytorch_results: Dict[str, Any],
        mindspore_results: Dict[str, Any],
        consistency_results: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        分析测试结果，分类失败原因
        
        Returns:
            {
                "bugs": [...]  # MindSpore bugs
                "known_differences": [...]  # 已知的框架差异
                "conversion_errors": [...]  # 转换错误
            }
        """
        analysis = {
            "bugs": [],
            "known_differences": [],
            "conversion_errors": [],
            "summary": {}
        }
        
        # 分析 PyTorch 测试结果
        if not pytorch_results.get("success", False):
            # PyTorch 测试失败 → 可能是转换错误或测试用例问题
            for failure in pytorch_results.get("failures", []):
                analysis["conversion_errors"].append({
                    "type": "pytorch_test_failure",
                    "test": failure.get("nodeid", "unknown"),
                    "error": failure.get("call", {}).get("longrepr", ""),
                    "severity": "medium"
                })
        
        # 分析 MindSpore 测试结果
        if not mindspore_results.get("success", False):
            # MindSpore 测试失败 → 可能是 MindSpore bug 或转换错误
            for failure in mindspore_results.get("failures", []):
                error_msg = failure.get("call", {}).get("longrepr", "")
                
                # 判断是否为已知差异
                if self._is_known_difference(error_msg):
                    analysis["known_differences"].append({
                        "type": "mindspore_known_difference",
                        "test": failure.get("nodeid", "unknown"),
                        "error": error_msg,
                        "severity": "low"
                    })
                else:
                    # 可能是 MindSpore bug
                    analysis["bugs"].append({
                        "type": "mindspore_bug",
                        "test": failure.get("nodeid", "unknown"),
                        "error": error_msg,
                        "severity": "high"
                    })
        
        # 分析一致性测试结果（最重要！）
        if not consistency_results.get("success", False):
            for failure in consistency_results.get("failures", []):
                error_msg = failure.get("call", {}).get("longrepr", "")
                test_name = failure.get("nodeid", "unknown")
                
                # 判断失败类型
                if "shape mismatch" in error_msg.lower():
                    bug_type = "shape_inconsistency"
                    severity = "high"
                elif "dtype mismatch" in error_msg.lower():
                    bug_type = "dtype_inconsistency"
                    severity = "high"
                elif "numerical inconsistency" in error_msg.lower():
                    bug_type = "numerical_inconsistency"
                    severity = "critical"
                else:
                    bug_type = "unknown_inconsistency"
                    severity = "high"
                
                # 判断是否为已知差异
                if self._is_known_difference(error_msg):
                    analysis["known_differences"].append({
                        "type": bug_type,
                        "test": test_name,
                        "error": error_msg,
                        "severity": "low"
                    })
                else:
                    # 这是一个 MindSpore bug！
                    analysis["bugs"].append({
                        "type": bug_type,
                        "test": test_name,
                        "error": error_msg,
                        "severity": severity,
                        "category": "consistency_failure"
                    })
        
        # 生成摘要
        analysis["summary"] = {
            "total_bugs": len(analysis["bugs"]),
            "critical_bugs": len([b for b in analysis["bugs"] if b["severity"] == "critical"]),
            "high_bugs": len([b for b in analysis["bugs"] if b["severity"] == "high"]),
            "known_differences": len(analysis["known_differences"]),
            "conversion_errors": len(analysis["conversion_errors"])
        }
        
        return analysis
    
    def _is_known_difference(self, error_msg: str) -> bool:
        """判断是否为已知的框架差异"""
        known_patterns = [
            "contiguous",  # MindSpore 不需要 contiguous
            "inplace operation",  # MindSpore 不支持某些 inplace 操作
            "requires_grad",  # 梯度相关差异
        ]
        return any(pattern in error_msg.lower() for pattern in known_patterns)

    def _apply_debugging_workflow(
        self, analysis: Dict[str, Any], task: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        应用问题定位调试流程（PLAN_AI_DRIVEN.md）
        判定：MindSpore 框架约束/bug → issue_list.md
             转换问题 → 建议补充 PyTorch_MindSpore_API_MAPPING.md
        """
        model_dir = task.get("model_dir", "")
        for bug in analysis.get("bugs", []):
            bug["_suggested_action"] = self._classify_bug_action(bug, task)
            if bug["_suggested_action"] == "framework_issue":
                bug["_minimal_repro_path"] = "issue_repro_examples/issue_N_*.py"
                bug["_register_to"] = "issue_list.md"
            else:
                bug["_suggested_action"] = "conversion_issue"
                bug["_register_to"] = "PyTorch_MindSpore_API_MAPPING.md §8.1"
        for err in analysis.get("conversion_errors", []):
            err["_register_to"] = "PyTorch_MindSpore_API_MAPPING.md"
        return analysis

    def _classify_bug_action(self, bug: Dict[str, Any], task: Dict[str, Any]) -> str:
        """判定 bug 属于框架问题还是转换问题"""
        error_msg = (bug.get("error") or "").lower()
        # 转换相关：易错 API、映射遗漏
        conversion_patterns = [
            "mint.concat", "mint.int64", "has_bias",
            "axis=1", "dim=1",  # 关键字参数问题
        ]
        if any(p in error_msg for p in conversion_patterns):
            return "conversion_issue"
        # 默认为框架问题，需最小化复现
        return "framework_issue"
    
    def _generate_bug_reports(
        self, 
        analysis: Dict[str, Any], 
        output_dir: str,
        model_info: Dict[str, Any]
    ) -> str:
        """生成详细的 bug 报告"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 生成主报告
        report_path = os.path.join(output_dir, "report.md")
        report_content = self._create_main_report(analysis, model_info)
        self.tools.write_file(report_path, report_content)
        
        # 为每个 bug 生成详细报告
        for i, bug in enumerate(analysis["bugs"], 1):
            bug_id = f"bug_{i:03d}_{bug['type']}"
            bug_report_path = os.path.join(output_dir, f"{bug_id}.md")
            bug_report_content = self._create_bug_report(bug, bug_id, model_info)
            self.tools.write_file(bug_report_path, bug_report_content)
        
        # 保存 JSON 格式的测试结果
        results_path = os.path.join(output_dir, "test_results.json")
        results_data = {
            "timestamp": time.time(),
            "model": model_info.get("model_name", "unknown"),
            "analysis": analysis
        }
        with open(results_path, 'w') as f:
            json.dump(results_data, f, indent=2)
        
        self.log(f"Bug reports generated: {report_path}")
        return report_path
    
    def _create_main_report(self, analysis: Dict[str, Any], model_info: Dict[str, Any]) -> str:
        """创建主报告"""
        summary = analysis["summary"]
        model_name = model_info.get("model_name", "Unknown")
        
        report = f"""# MindSpore Bug 分析报告

## 模型信息
- **模型名称**: {model_name}
- **生成时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}

## 摘要
- **发现的 Bug 总数**: {summary["total_bugs"]}
  - 严重 (Critical): {summary["critical_bugs"]}
  - 高 (High): {summary["high_bugs"]}
- **已知差异**: {summary["known_differences"]}
- **转换错误**: {summary["conversion_errors"]}

## Bug 列表

"""
        
        # 添加 bug 列表（含调试流程判定结果）
        for i, bug in enumerate(analysis["bugs"], 1):
            bug_id = f"bug_{i:03d}_{bug['type']}"
            action = bug.get("_suggested_action", "")
            register_to = bug.get("_register_to", "")
            report += f"### {bug_id}\n"
            report += f"- **类型**: {bug['type']}\n"
            report += f"- **严重性**: {bug['severity']}\n"
            report += f"- **测试**: {bug['test']}\n"
            if action == "framework_issue":
                report += f"- **判定**: MindSpore 框架约束/bug → 生成最小复现，登记 {register_to}\n"
            else:
                report += f"- **判定**: 转换问题 → 补充 {register_to}\n"
            report += f"- **详细报告**: [{bug_id}.md](./{bug_id}.md)\n\n"
        
        # 添加已知差异
        if analysis["known_differences"]:
            report += "## 已知框架差异\n\n"
            for diff in analysis["known_differences"]:
                report += f"- **{diff['type']}**: {diff['test']}\n"
        
        # 添加转换错误
        if analysis["conversion_errors"]:
            report += "## 转换错误\n\n"
            for error in analysis["conversion_errors"]:
                report += f"- **{error['type']}**: {error['test']}\n"
        
        report += "\n## 建议\n\n"
        if summary["total_bugs"] > 0:
            report += "1. 优先修复严重 (Critical) 和高 (High) 级别的 bug\n"
            report += "2. 框架问题：生成最小复现至 issue_repro_examples/，登记 issue_list.md，可向 MindSpore 社区提单\n"
            report += "3. 转换问题：在 PyTorch_MindSpore_API_MAPPING.md 补充映射/易错点\n"
        else:
            report += "未发现 MindSpore bug，转换成功！\n"
        
        return report
    
    def _create_bug_report(self, bug: Dict[str, Any], bug_id: str, model_info: Dict[str, Any]) -> str:
        """创建单个 bug 的详细报告"""
        model_name = model_info.get("model_name", "Unknown")
        
        report = f"""# Bug 报告: {bug_id}

## 基本信息
- **Bug ID**: {bug_id}
- **类型**: {bug['type']}
- **严重性**: {bug['severity']}
- **模型**: {model_name}
- **发现时间**: {time.strftime("%Y-%m-%d %H:%M:%S")}

## 测试信息
- **测试用例**: {bug['test']}

## 错误描述
```
{bug['error']}
```

## 复现步骤
1. 运行测试用例: `pytest {bug['test']} -v`
2. 观察输出，确认错误

## 预期行为
PyTorch 和 MindSpore 的输出应该一致（shape、dtype、数值）

## 实际行为
{self._extract_actual_behavior(bug)}

## 环境信息
- **框架**: MindSpore
- **硬件**: Ascend
- **模型**: {model_name}

## 建议
{self._generate_bug_fix_suggestion(bug)}

## 调试流程判定
- **类型**: {bug.get('_suggested_action', '')} 
- **登记**: {bug.get('_register_to', '')}

## 相关文件
- 测试文件: `test_case/{os.path.basename(bug['test'])}`
- PyTorch 实现: `decoupling_code/`
- MindSpore 实现: `mindspore_code/`
"""
        
        return report
    
    def _extract_actual_behavior(self, bug: Dict[str, Any]) -> str:
        """提取实际行为描述"""
        error = bug['error']
        
        if "shape mismatch" in error.lower():
            return "输出张量的形状不一致"
        elif "dtype mismatch" in error.lower():
            return "输出张量的数据类型不一致"
        elif "numerical inconsistency" in error.lower():
            return "输出张量的数值存在显著差异"
        else:
            return "详见错误描述"
    
    def _generate_bug_fix_suggestion(self, bug: Dict[str, Any]) -> str:
        """生成修复建议"""
        bug_type = bug['type']
        
        suggestions = {
            "shape_inconsistency": "检查 MindSpore 中的张量操作（reshape、view、transpose 等）是否与 PyTorch 行为一致",
            "dtype_inconsistency": "检查 MindSpore 中的数据类型转换和默认数据类型设置",
            "numerical_inconsistency": "检查 MindSpore 中的数值计算精度，特别是激活函数、归一化层等",
            "mindspore_bug": "这可能是 MindSpore 框架的 bug，建议提交给 MindSpore 团队"
        }
        
        return suggestions.get(bug_type, "需要进一步分析")
