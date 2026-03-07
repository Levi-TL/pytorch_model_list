"""解耦 Agent - 从 transformers 中解耦模型代码"""

import os
import re
from typing import Dict, Any, List
from .base import BaseAgent


class DecoupleAgent(BaseAgent):
    """
    解耦 Agent：从 transformers 库中提取纯 PyTorch 代码
    
    核心职责：
    1. 识别模型的核心文件（modeling, configuration, image_processing 等）
    2. 提取代码并移除 transformers 依赖
    3. 修复导入路径
    4. 验证代码语法
    """
    
    def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行解耦任务
        
        Args:
            task: {
                "model_input": "Salesforce/blip2-opt-2.7b" 或本地路径,
                "output_dir": "models/xxx/decoupling_code",
                "model_info": {...}
            }
        
        Returns:
            {
                "success": True/False,
                "output_files": [...],
                "summary": {...}
            }
        """
        model_input = task["model_input"]
        output_dir = task["output_dir"]
        model_info = task.get("model_info", {})
        
        self.log(f"Starting decoupling for: {model_input}")
        
        # 步骤 1：下载或定位模型文件
        model_files = self._locate_model_files(model_input)
        if not model_files:
            return {"success": False, "error": "Failed to locate model files"}
        
        # 步骤 2：提取核心文件
        extracted_files = []
        for file_info in model_files:
            result = self._extract_file(file_info, output_dir)
            if result["success"]:
                extracted_files.append(result["output_path"])
        
        # 步骤 3：修复导入路径
        for filepath in extracted_files:
            self._fix_imports(filepath)
        
        # 步骤 4：验证语法
        validation_results = []
        for filepath in extracted_files:
            result = self.tools.check_file_syntax(filepath)
            validation_results.append({
                "file": filepath,
                "valid": result["valid"],
                "error": result.get("error", "")
            })
        
        all_valid = all(r["valid"] for r in validation_results)
        
        return {
            "success": all_valid,
            "output_files": extracted_files,
            "validation": validation_results,
            "summary": {
                "total_files": len(extracted_files),
                "valid_files": sum(1 for r in validation_results if r["valid"])
            }
        }
    
    def _locate_model_files(self, model_input: str) -> List[Dict[str, str]]:
        """
        定位模型文件
        
        Returns:
            [
                {"type": "modeling", "path": "..."},
                {"type": "configuration", "path": "..."},
                ...
            ]
        """
        # 检查是否为本地路径
        if os.path.exists(model_input):
            return self._scan_local_model(model_input)
        
        # 尝试从 transformers 缓存中查找
        return self._locate_from_transformers(model_input)
    
    def _scan_local_model(self, model_path: str) -> List[Dict[str, str]]:
        """扫描本地模型目录"""
        files = []
        for filename in os.listdir(model_path):
            if not filename.endswith(".py"):
                continue
            
            file_type = self._classify_file(filename)
            if file_type:
                files.append({
                    "type": file_type,
                    "path": os.path.join(model_path, filename)
                })
        
        return files
    
    def _locate_from_transformers(self, model_name: str) -> List[Dict[str, str]]:
        """从 transformers 库中定位模型文件"""
        try:
            # 尝试导入模型以触发下载
            cmd = f"python -c \"from transformers import AutoModel; AutoModel.from_pretrained('{model_name}')\""
            result = self.tools.run_command(cmd)
            
            if not result["success"]:
                self.log(f"Failed to download model: {model_name}", "error")
                return []
            
            # 查找缓存位置
            import transformers
            cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")
            
            # 搜索模型文件
            search_result = self.tools.run_command(f"find {cache_dir} -name '*{model_name}*.py' -type f")
            if search_result["success"]:
                paths = search_result["stdout"].strip().split('\n')
                files = []
                for path in paths:
                    if path:
                        file_type = self._classify_file(os.path.basename(path))
                        if file_type:
                            files.append({"type": file_type, "path": path})
                return files
        except Exception as e:
            self.log(f"Error locating from transformers: {e}", "error")
        
        return []
    
    def _classify_file(self, filename: str) -> str:
        """
        分类文件类型
        
        Returns:
            "modeling" | "configuration" | "image_processing" | "tokenization" | "processing" | "utils" | None
        """
        if "modeling_" in filename:
            return "modeling"
        elif "configuration_" in filename:
            return "configuration"
        elif "image_processing_" in filename:
            return "image_processing"
        elif "tokenization_" in filename or "tokenizer_" in filename:
            return "tokenization"
        elif "processing_" in filename:
            return "processing"
        elif filename == "utils.py":
            return "utils"
        return None
    
    def _extract_file(self, file_info: Dict[str, str], output_dir: str) -> Dict[str, Any]:
        """提取单个文件"""
        source_path = file_info["path"]
        file_type = file_info["type"]
        
        # 读取源文件
        content = self.tools.read_file(source_path)
        if content.startswith("Error"):
            return {"success": False, "error": content}
        
        # 移除 transformers 特定导入
        content = self._remove_transformers_imports(content)
        
        # 生成输出路径
        filename = os.path.basename(source_path)
        output_path = os.path.join(output_dir, filename)
        
        # 写入文件
        result = self.tools.write_file(output_path, content)
        
        if result["success"]:
            self.log(f"Extracted: {filename}")
            return {"success": True, "output_path": output_path}
        else:
            return {"success": False, "error": result["error"]}
    
    def _remove_transformers_imports(self, content: str) -> str:
        """移除 transformers 特定导入"""
        lines = content.split('\n')
        new_lines = []
        
        for line in lines:
            # 跳过 transformers 导入
            if re.match(r'^\s*from\s+transformers', line):
                # 保留部分通用导入（如 PreTrainedModel）
                if any(x in line for x in ["PreTrainedModel", "PretrainedConfig", "PreTrainedConfig"]):
                    # 转换为本地导入
                    line = re.sub(r'from\s+transformers\.[^\s]+', 'from .', line)
                    new_lines.append(line)
                else:
                    # 注释掉其他 transformers 导入
                    new_lines.append(f"# {line}")
            elif re.match(r'^\s*import\s+transformers', line):
                new_lines.append(f"# {line}")
            else:
                new_lines.append(line)
        
        return '\n'.join(new_lines)
    
    def _fix_imports(self, filepath: str):
        """修复导入路径"""
        content = self.tools.read_file(filepath)
        if content.startswith("Error"):
            return
        
        # 替换常见的导入模式
        replacements = [
            (r'from\s+transformers\.models\.[^\.]+\.', 'from .'),
            (r'from\s+transformers\.', 'from .'),
        ]
        
        for pattern, replacement in replacements:
            content = re.sub(pattern, replacement, content)
        
        # 写回文件
        self.tools.write_file(filepath, content)
