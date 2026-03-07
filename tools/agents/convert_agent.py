"""转换 Agent - 将 PyTorch 代码转换为 MindSpore 代码"""

import os
import re
from typing import Dict, Any, List, Tuple
from .base import BaseAgent


class ConvertAgent(BaseAgent):
    """
    转换 Agent：将 PyTorch 代码转换为 MindSpore 代码
    
    核心原则（见 PLAN_AI_DRIVEN.md 阶段 3）：
    - 结构对齐、逐一替换：类数、方法数、分支一致，行数接近
    - 禁止精简实现：完整覆盖所有类、分支
    - 仅替换框架 API：torch→mint, nn.Module→nn.Cell, forward→construct
    
    参考文档：PyTorch_MindSpore_API_MAPPING.md
    """
    
    def __init__(self, tools, memory):
        super().__init__(tools, memory)
        self._load_mapping_rules()
    
    def _load_mapping_rules(self):
        """加载 API 映射规则"""
        self.api_mappings = {
            # 基础模块
            "torch.nn.Module": "mindspore.nn.Cell",
            "nn.Module": "nn.Cell",
            
            # 常用层（mint 兼容层与 PyTorch 参数一致，用 bias 非 has_bias）
            "nn.Linear": "mint.nn.Linear",
            "nn.Dropout": "nn.Dropout",
            "nn.LayerNorm": "nn.LayerNorm",
            "nn.Embedding": "nn.Embedding",
            "nn.Conv2d": "nn.Conv2d",
            
            # 激活函数
            "nn.GELU": "nn.GELU",
            "nn.ReLU": "nn.ReLU",
            "nn.Sigmoid": "nn.Sigmoid",
            "nn.Tanh": "nn.Tanh",
            "F.gelu": "mint.gelu",
            "F.relu": "mint.relu",
            "F.sigmoid": "mint.sigmoid",
            "F.tanh": "mint.tanh",
            
            # 张量操作
            "torch.cat": "mint.cat",
            "torch.stack": "mint.stack",
            "torch.split": "mint.split",
            "torch.mean": "mint.mean",
            "torch.sum": "mint.sum",
            "torch.max": "mint.max",
            "torch.min": "mint.min",
            "torch.bmm": "mint.bmm",
            "torch.matmul": "mint.matmul",
            "torch.einsum": "mint.einsum",
            
            # 函数式操作
            "F.softmax": "mint.softmax",
            "F.log_softmax": "mint.log_softmax",
            "F.normalize": "mint.normalize",
            "F.interpolate": "mint.interpolate",
            "F.pad": "mint.pad",
            
            # 初始化
            "nn.init.normal_": "initializer.Normal",
            "nn.init.xavier_uniform_": "initializer.XavierUniform",
            "nn.init.xavier_normal_": "initializer.XavierNormal",
            "nn.init.constant_": "initializer.Constant",
            
            # 其他
            "torch.zeros": "mint.zeros",
            "torch.ones": "mint.ones",
            "torch.randn": "mint.randn",
            "torch.arange": "mint.arange",
            "torch.tensor": "mint.tensor",
        }
        
        # 方法名映射（注意：.size() 由下方正则单独处理，不在此映射）
        self.method_mappings = {
            "forward": "construct",
            ".view(": ".reshape(",
            ".contiguous()": "",  # MindSpore 不需要 contiguous
        }
        
        # 导入映射
        self.import_mappings = {
            "import torch": "import mindspore",
            "import torch.nn as nn": "import mindspore.nn as nn",
            "import torch.nn.functional as F": "import mindspore.mint as mint",
            "from torch import nn": "from mindspore import nn",
            "from torch.nn import": "from mindspore.nn import",
        }
    
    def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行转换任务
        
        Args:
            task: {
                "input_dir": "models/xxx/decoupling_code",
                "output_dir": "models/xxx/mindspore_code",
                "model_info": {...}
            }
        
        Returns:
            {
                "success": True/False,
                "output_files": [...],
                "conversion_summary": {...}
            }
        """
        input_dir = task["input_dir"]
        output_dir = task["output_dir"]
        
        self.log(f"Starting conversion from {input_dir} to {output_dir}")
        
        # 步骤 1：识别文件并排序
        files = self._identify_and_sort_files(input_dir)
        if not files:
            return {"success": False, "error": "No files found to convert"}
        
        # 步骤 2：逐个转换文件
        converted_files = []
        conversion_details = []
        
        for file_info in files:
            result = self._convert_file(file_info, output_dir)
            if result["success"]:
                converted_files.append(result["output_path"])
                conversion_details.append({
                    "file": os.path.basename(result["output_path"]),
                    "type": file_info["type"],
                    "changes": result["changes"]
                })
            else:
                self.log(f"Failed to convert {file_info['path']}: {result.get('error')}", "error")
        
        # 步骤 3：验证转换结果
        validation_results = []
        for filepath in converted_files:
            result = self.tools.check_file_syntax(filepath)
            validation_results.append({
                "file": filepath,
                "valid": result["valid"],
                "error": result.get("error", "")
            })
        
        all_valid = all(r["valid"] for r in validation_results)
        
        return {
            "success": all_valid,
            "output_files": converted_files,
            "conversion_details": conversion_details,
            "validation": validation_results,
            "summary": {
                "total_files": len(converted_files),
                "valid_files": sum(1 for r in validation_results if r["valid"])
            }
        }
    
    def _identify_and_sort_files(self, input_dir: str) -> List[Dict[str, str]]:
        """
        识别并排序文件（按照转换顺序）
        
        Returns:
            [
                {"type": "utils", "path": "...", "priority": 1},
                {"type": "configuration", "path": "...", "priority": 2},
                ...
            ]
        """
        files = []
        
        for filename in os.listdir(input_dir):
            if not filename.endswith(".py"):
                continue
            
            filepath = os.path.join(input_dir, filename)
            file_type, priority = self._classify_file_for_conversion(filename)
            
            if file_type:
                files.append({
                    "type": file_type,
                    "path": filepath,
                    "priority": priority
                })
        
        # 按优先级排序
        files.sort(key=lambda x: x["priority"])
        
        return files
    
    def _classify_file_for_conversion(self, filename: str) -> Tuple[str, int]:
        """
        分类文件并分配优先级
        
        Returns:
            (file_type, priority)
            priority: 1=utils, 2=configuration, 3=modeling, 4=auxiliary
        """
        if "utils" in filename:
            return ("utils", 1)
        elif "configuration_" in filename or "config_" in filename:
            return ("configuration", 2)
        elif "modeling_" in filename or "model_" in filename:
            return ("modeling", 3)
        elif any(x in filename for x in ["tokenization_", "processing_", "image_processing_"]):
            return ("auxiliary", 4)
        return (None, 999)
    
    def _convert_file(self, file_info: Dict[str, str], output_dir: str) -> Dict[str, Any]:
        """转换单个文件"""
        source_path = file_info["path"]
        file_type = file_info["type"]
        
        self.log(f"Converting {file_type}: {os.path.basename(source_path)}")
        
        # 读取源文件
        content = self.tools.read_file(source_path)
        if content.startswith("Error"):
            return {"success": False, "error": content}
        
        # 应用转换规则
        converted_content, changes = self._apply_conversion_rules(content, file_type)
        
        # 生成输出路径
        filename = os.path.basename(source_path)
        output_path = os.path.join(output_dir, filename)
        
        # 写入文件
        result = self.tools.write_file(output_path, converted_content)
        
        if result["success"]:
            return {
                "success": True,
                "output_path": output_path,
                "changes": changes
            }
        else:
            return {"success": False, "error": result["error"]}
    
    def _apply_conversion_rules(self, content: str, file_type: str) -> Tuple[str, Dict[str, int]]:
        """
        应用转换规则
        
        Returns:
            (converted_content, changes_count)
        """
        changes = {
            "imports": 0,
            "api_calls": 0,
            "methods": 0
        }
        
        # 1. 转换导入语句
        for old_import, new_import in self.import_mappings.items():
            if old_import in content:
                content = content.replace(old_import, new_import)
                changes["imports"] += content.count(new_import)
        
        # 2. 转换 API 调用
        for old_api, new_api in self.api_mappings.items():
            if old_api in content:
                # 使用正则确保完整匹配（避免部分匹配）
                pattern = r'\b' + re.escape(old_api) + r'\b'
                count = len(re.findall(pattern, content))
                content = re.sub(pattern, new_api, content)
                changes["api_calls"] += count
        
        # 3. 先处理 .size() 转换（必须在 method_mappings 之前，避免破坏）
        # .size(n) -> .shape[n], .size() -> .shape
        content = re.sub(r'\.size\((\d+)\)', r'.shape[\1]', content)
        content = re.sub(r'\.size\(\)', r'.shape', content)

        # 4. 转换方法名
        for old_method, new_method in self.method_mappings.items():
            if old_method in content:
                if old_method == "forward":
                    # 只转换方法定义，不转换调用
                    pattern = r'\bdef\s+forward\s*\('
                    content = re.sub(pattern, 'def construct(', content)
                    changes["methods"] += 1
                else:
                    count = content.count(old_method)
                    content = content.replace(old_method, new_method)
                    changes["methods"] += count
        
        return content, changes
