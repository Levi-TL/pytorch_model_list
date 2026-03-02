"""AI Agent 工具集"""

import os
import ast
import subprocess
import json
from typing import Dict, List, Any, Optional
from pathlib import Path


class AgentTools:
    """AI Agent 可调用的工具集"""
    
    def __init__(self, workspace_root: str = None):
        self.workspace_root = workspace_root or os.getcwd()
    
    # ==================== 文件操作 ====================
    
    def read_file(self, path: str) -> str:
        """读取文件内容"""
        full_path = self._resolve_path(path)
        try:
            with open(full_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error reading file: {e}"
    
    def write_file(self, path: str, content: str) -> Dict[str, Any]:
        """写入文件"""
        full_path = self._resolve_path(path)
        try:
            os.makedirs(os.path.dirname(full_path), exist_ok=True)
            with open(full_path, 'w', encoding='utf-8') as f:
                f.write(content)
            return {"success": True, "path": full_path}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def list_files(self, directory: str, pattern: str = "*.py") -> List[str]:
        """列出目录中的文件"""
        full_path = self._resolve_path(directory)
        try:
            path_obj = Path(full_path)
            files = list(path_obj.glob(pattern))
            return [str(f.relative_to(self.workspace_root)) for f in files]
        except Exception as e:
            return []
    
    def file_exists(self, path: str) -> bool:
        """检查文件是否存在"""
        full_path = self._resolve_path(path)
        return os.path.exists(full_path)
    
    # ==================== 代码分析 ====================
    
    def parse_python(self, code: str) -> Dict[str, Any]:
        """
        解析 Python 代码（AST）
        
        Returns:
            {
                "classes": [...],
                "functions": [...],
                "imports": [...]
            }
        """
        try:
            tree = ast.parse(code)
            classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
            functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
            imports = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imports.extend([alias.name for alias in node.names])
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    imports.extend([f"{module}.{alias.name}" for alias in node.names])
            
            return {
                "success": True,
                "classes": classes,
                "functions": functions,
                "imports": imports
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def count_definitions(self, code: str) -> Dict[str, int]:
        """统计代码中的类和函数数量"""
        result = self.parse_python(code)
        if result["success"]:
            return {
                "classes": len(result["classes"]),
                "functions": len(result["functions"])
            }
        return {"classes": 0, "functions": 0}
    
    # ==================== 命令执行 ====================
    
    def run_command(self, cmd: str, cwd: str = None) -> Dict[str, Any]:
        """
        执行命令
        
        Returns:
            {
                "success": True/False,
                "stdout": "...",
                "stderr": "...",
                "returncode": 0
            }
        """
        try:
            cwd = self._resolve_path(cwd) if cwd else self.workspace_root
            result = subprocess.run(
                cmd,
                shell=True,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=300
            )
            return {
                "success": result.returncode == 0,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "returncode": result.returncode
            }
        except subprocess.TimeoutExpired:
            return {"success": False, "error": "Command timeout"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def search_code(self, pattern: str, path: str = ".") -> List[str]:
        """搜索代码（使用 ripgrep）"""
        full_path = self._resolve_path(path)
        result = self.run_command(f"rg '{pattern}' {full_path}")
        if result["success"]:
            return result["stdout"].strip().split('\n') if result["stdout"] else []
        return []
    
    # ==================== 测试执行 ====================
    
    def run_pytest(self, test_path: str, markers: str = None, verbose: bool = True) -> Dict[str, Any]:
        """
        运行 pytest 测试
        
        Args:
            test_path: 测试文件或目录
            markers: pytest markers（如 "pytorch" 或 "mindspore" 或 "consistency"）
            verbose: 是否显示详细输出
        
        Returns:
            {
                "success": True/False,
                "passed": 10,
                "failed": 2,
                "skipped": 1,
                "total": 13,
                "failures": [...]
            }
        """
        cmd = f"pytest {test_path}"
        if markers:
            cmd += f" -m {markers}"
        if verbose:
            cmd += " -v"
        cmd += " --tb=short --json-report --json-report-file=.pytest_report.json"
        
        result = self.run_command(cmd)
        
        # 解析 pytest 输出
        try:
            report_path = os.path.join(self.workspace_root, ".pytest_report.json")
            if os.path.exists(report_path):
                with open(report_path, 'r') as f:
                    report = json.load(f)
                return {
                    "success": result["success"],
                    "passed": report["summary"]["passed"],
                    "failed": report["summary"]["failed"],
                    "skipped": report["summary"].get("skipped", 0),
                    "total": report["summary"]["total"],
                    "failures": report.get("tests", []),
                    "raw_output": result["stdout"]
                }
        except:
            # 如果无法解析 JSON 报告，回退到简单解析
            return self._parse_pytest_simple(result)
    
    def _parse_pytest_simple(self, result: Dict) -> Dict[str, Any]:
        """简单解析 pytest 输出"""
        output = result["stdout"]
        passed = output.count(" PASSED")
        failed = output.count(" FAILED")
        skipped = output.count(" SKIPPED")
        return {
            "success": result["success"],
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "total": passed + failed + skipped,
            "raw_output": output
        }
    
    # ==================== 数值对比 ====================
    
    def compare_tensors(self, tensor1_info: Dict, tensor2_info: Dict) -> Dict[str, Any]:
        """
        对比两个张量的信息
        
        Args:
            tensor1_info: {"shape": [...], "dtype": "...", "values": [...]}
            tensor2_info: {"shape": [...], "dtype": "...", "values": [...]}
        
        Returns:
            {
                "shape_match": True/False,
                "dtype_match": True/False,
                "max_diff": 0.001,
                "is_acceptable": True/False
            }
        """
        shape_match = tensor1_info["shape"] == tensor2_info["shape"]
        dtype_match = tensor1_info["dtype"] == tensor2_info["dtype"]
        
        max_diff = 0.0
        if "values" in tensor1_info and "values" in tensor2_info:
            import numpy as np
            try:
                diff = np.abs(np.array(tensor1_info["values"]) - np.array(tensor2_info["values"]))
                max_diff = float(np.max(diff))
            except:
                max_diff = float('inf')
        
        is_acceptable = shape_match and dtype_match and max_diff < 1e-4
        
        return {
            "shape_match": shape_match,
            "dtype_match": dtype_match,
            "max_diff": max_diff,
            "is_acceptable": is_acceptable
        }
    
    # ==================== 辅助方法 ====================
    
    def _resolve_path(self, path: str) -> str:
        """解析路径（相对路径转绝对路径）"""
        if os.path.isabs(path):
            return path
        return os.path.join(self.workspace_root, path)
    
    def check_python_syntax(self, code: str) -> Dict[str, Any]:
        """检查 Python 代码语法"""
        try:
            ast.parse(code)
            return {"success": True, "valid": True}
        except SyntaxError as e:
            return {
                "success": True,
                "valid": False,
                "error": str(e),
                "line": e.lineno
            }
    
    def check_file_syntax(self, filepath: str) -> Dict[str, Any]:
        """检查文件语法"""
        result = self.run_command(f"python -m py_compile {filepath}")
        return {
            "success": result["success"],
            "valid": result["success"],
            "error": result.get("stderr", "")
        }
