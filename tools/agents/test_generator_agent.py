"""测试生成 Agent - 生成高质量的对比测试用例"""

import os
from typing import Dict, Any, List
from .base import BaseAgent


class TestGeneratorAgent(BaseAgent):
    """
    测试生成 Agent：生成 PyTorch 和 MindSpore 的对比测试用例
    
    核心职责：
    1. 分析模型结构，识别关键测试点
    2. 生成 PyTorch 测试用例（test_pytorch_*.py）
    3. 生成 MindSpore 测试用例（test_mindspore_*.py）
    4. 生成一致性对比测试（test_pytorch_mindspore_consistency.py）
    5. 确保测试覆盖：shape、dtype、数值一致性
    """
    
    def execute(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行测试生成任务
        
        Args:
            task: {
                "model_dir": "models/xxx",
                "decouple_dir": "models/xxx/decoupling_code",
                "mindspore_dir": "models/xxx/mindspore_code",
                "output_dir": "models/xxx/test_case",
                "model_info": {...}
            }
        
        Returns:
            {
                "success": True/False,
                "test_files": [...],
                "summary": {...}
            }
        """
        model_dir = task["model_dir"]
        decouple_dir = task["decouple_dir"]
        mindspore_dir = task["mindspore_dir"]
        output_dir = task["output_dir"]
        model_info = task.get("model_info", {})
        
        self.log(f"Generating test cases for {model_info.get('model_name', 'model')}")
        
        # 步骤 1：分析模型结构
        model_structure = self._analyze_model_structure(decouple_dir, mindspore_dir)
        
        # 步骤 2：生成 PyTorch 测试
        pytorch_test = self._generate_pytorch_test(model_structure, decouple_dir, output_dir)
        
        # 步骤 3：生成 MindSpore 测试
        mindspore_test = self._generate_mindspore_test(model_structure, mindspore_dir, output_dir)
        
        # 步骤 4：生成一致性对比测试（最重要！）
        consistency_test = self._generate_consistency_test(
            model_structure, decouple_dir, mindspore_dir, output_dir
        )
        
        test_files = [
            pytorch_test["path"],
            mindspore_test["path"],
            consistency_test["path"]
        ]
        
        return {
            "success": True,
            "test_files": test_files,
            "summary": {
                "pytorch_tests": pytorch_test["test_count"],
                "mindspore_tests": mindspore_test["test_count"],
                "consistency_tests": consistency_test["test_count"]
            }
        }
    
    def _analyze_model_structure(self, decouple_dir: str, mindspore_dir: str) -> Dict[str, Any]:
        """分析模型结构"""
        structure = {
            "main_classes": [],
            "config_class": None,
            "has_vision": False,
            "has_text": False
        }
        
        # 扫描 modeling 文件（list_files 返回相对 workspace 的完整路径）
        modeling_files = self.tools.list_files(decouple_dir, "modeling_*.py")
        if modeling_files:
            modeling_path = modeling_files[0]  # 已是完整相对路径
            content = self.tools.read_file(modeling_path)
            result = self.tools.parse_python(content)
            
            if result["success"]:
                # 识别主要模型类（通常包含 "Model" 或 "ForConditionalGeneration"）
                for cls in result["classes"]:
                    if "Model" in cls and not cls.startswith("_"):
                        structure["main_classes"].append(cls)
        
        # 扫描 configuration 文件
        config_files = self.tools.list_files(decouple_dir, "configuration_*.py")
        if config_files:
            config_path = config_files[0]  # 已是完整相对路径
            content = self.tools.read_file(config_path)
            result = self.tools.parse_python(content)
            
            if result["success"]:
                for cls in result["classes"]:
                    if "Config" in cls:
                        structure["config_class"] = cls
                        break
        
        # 检测模态
        if any("image" in f.lower() or "vision" in f.lower() for f in os.listdir(decouple_dir)):
            structure["has_vision"] = True
        if any("text" in f.lower() or "tokenizer" in f.lower() for f in os.listdir(decouple_dir)):
            structure["has_text"] = True
        
        return structure
    
    def _generate_pytorch_test(self, structure: Dict, decouple_dir: str, output_dir: str) -> Dict[str, Any]:
        """生成 PyTorch 测试用例"""
        model_name = os.path.basename(os.path.dirname(decouple_dir))
        test_content = self._create_pytorch_test_template(structure, model_name)
        
        output_path = os.path.join(output_dir, f"test_pytorch_{model_name}.py")
        self.tools.write_file(output_path, test_content)
        
        return {
            "path": output_path,
            "test_count": len(structure["main_classes"])
        }
    
    def _generate_mindspore_test(self, structure: Dict, mindspore_dir: str, output_dir: str) -> Dict[str, Any]:
        """生成 MindSpore 测试用例"""
        model_name = os.path.basename(os.path.dirname(mindspore_dir))
        test_content = self._create_mindspore_test_template(structure, model_name)
        
        output_path = os.path.join(output_dir, f"test_mindspore_{model_name}.py")
        self.tools.write_file(output_path, test_content)
        
        return {
            "path": output_path,
            "test_count": len(structure["main_classes"])
        }
    
    def _generate_consistency_test(
        self, structure: Dict, decouple_dir: str, mindspore_dir: str, output_dir: str
    ) -> Dict[str, Any]:
        """生成一致性对比测试（核心测试）"""
        model_name = os.path.basename(os.path.dirname(decouple_dir))
        test_content = self._create_consistency_test_template(structure, model_name)
        
        output_path = os.path.join(output_dir, "test_pytorch_mindspore_consistency.py")
        self.tools.write_file(output_path, test_content)
        
        return {
            "path": output_path,
            "test_count": len(structure["main_classes"]) * 3  # shape + dtype + numerical
        }
    
    def _create_pytorch_test_template(self, structure: Dict, model_name: str) -> str:
        """创建 PyTorch 测试模板"""
        main_class = structure["main_classes"][0] if structure["main_classes"] else "Model"
        config_class = structure["config_class"] or "Config"
        
        return f'''"""PyTorch {model_name} 模型测试"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "decoupling_code"))

from modeling_{model_name} import {main_class}
from configuration_{model_name} import {config_class}


@pytest.mark.pytorch
class TestPyTorch{main_class}:
    """测试 PyTorch 版本的 {main_class}"""
    
    @pytest.fixture
    def config(self):
        """创建测试配置"""
        return {config_class}()
    
    @pytest.fixture
    def model(self, config):
        """创建测试模型"""
        model = {main_class}(config)
        model.eval()
        return model
    
    def test_model_initialization(self, model):
        """测试模型初始化"""
        assert model is not None
        assert isinstance(model, {main_class})
    
    def test_forward_pass(self, model):
        """测试前向传播"""
        batch_size = 2
        seq_length = 10
        
        # 创建虚拟输入
        input_ids = torch.randint(0, 1000, (batch_size, seq_length))
        
        with torch.no_grad():
            outputs = model(input_ids)
        
        # 验证输出
        assert outputs is not None
        if hasattr(outputs, "last_hidden_state"):
            assert outputs.last_hidden_state.shape[0] == batch_size
            assert outputs.last_hidden_state.shape[1] == seq_length
    
    def test_output_shape(self, model):
        """测试输出形状"""
        input_ids = torch.randint(0, 1000, (1, 5))
        
        with torch.no_grad():
            outputs = model(input_ids)
        
        if hasattr(outputs, "last_hidden_state"):
            assert len(outputs.last_hidden_state.shape) == 3
    
    def test_output_dtype(self, model):
        """测试输出数据类型"""
        input_ids = torch.randint(0, 1000, (1, 5))
        
        with torch.no_grad():
            outputs = model(input_ids)
        
        if hasattr(outputs, "last_hidden_state"):
            assert outputs.last_hidden_state.dtype == torch.float32
'''
    
    def _create_mindspore_test_template(self, structure: Dict, model_name: str) -> str:
        """创建 MindSpore 测试模板"""
        main_class = structure["main_classes"][0] if structure["main_classes"] else "Model"
        config_class = structure["config_class"] or "Config"
        
        return f'''"""MindSpore {model_name} 模型测试"""

import pytest
import mindspore
import mindspore.mint as mint
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mindspore_code"))

from modeling_{model_name} import {main_class}
from configuration_{model_name} import {config_class}


@pytest.mark.mindspore
class TestMindSpore{main_class}:
    """测试 MindSpore 版本的 {main_class}"""
    
    @pytest.fixture
    def config(self):
        """创建测试配置"""
        return {config_class}()
    
    @pytest.fixture
    def model(self, config):
        """创建测试模型"""
        model = {main_class}(config)
        model.set_train(False)
        return model
    
    def test_model_initialization(self, model):
        """测试模型初始化"""
        assert model is not None
        assert isinstance(model, {main_class})
    
    def test_construct_pass(self, model):
        """测试 construct 方法"""
        batch_size = 2
        seq_length = 10
        
        # 创建虚拟输入
        input_ids = mint.randint(0, 1000, (batch_size, seq_length))
        
        outputs = model(input_ids)
        
        # 验证输出
        assert outputs is not None
        if hasattr(outputs, "last_hidden_state"):
            assert outputs.last_hidden_state.shape[0] == batch_size
            assert outputs.last_hidden_state.shape[1] == seq_length
    
    def test_output_shape(self, model):
        """测试输出形状"""
        input_ids = mint.randint(0, 1000, (1, 5))
        
        outputs = model(input_ids)
        
        if hasattr(outputs, "last_hidden_state"):
            assert len(outputs.last_hidden_state.shape) == 3
    
    def test_output_dtype(self, model):
        """测试输出数据类型"""
        input_ids = mint.randint(0, 1000, (1, 5))
        
        outputs = model(input_ids)
        
        if hasattr(outputs, "last_hidden_state"):
            assert outputs.last_hidden_state.dtype == mindspore.float32
'''
    
    def _create_consistency_test_template(self, structure: Dict, model_name: str) -> str:
        """创建一致性对比测试模板（最重要！）"""
        main_class = structure["main_classes"][0] if structure["main_classes"] else "Model"
        config_class = structure["config_class"] or "Config"
        
        return f'''"""PyTorch 与 MindSpore 一致性对比测试"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "decoupling_code"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "mindspore_code"))

import torch
import mindspore
import mindspore.mint as mint


@pytest.mark.consistency
class TestPyTorchMindSporeConsistency:
    """测试 PyTorch 和 MindSpore 实现的一致性"""
    
    @pytest.fixture
    def pytorch_model(self):
        """创建 PyTorch 模型"""
        from decoupling_code.modeling_{model_name} import {main_class} as PyTorchModel
        from decoupling_code.configuration_{model_name} import {config_class}
        
        config = {config_class}()
        model = PyTorchModel(config)
        model.eval()
        return model
    
    @pytest.fixture
    def mindspore_model(self):
        """创建 MindSpore 模型"""
        from mindspore_code.modeling_{model_name} import {main_class} as MindSporeModel
        from mindspore_code.configuration_{model_name} import {config_class}
        
        config = {config_class}()
        model = MindSporeModel(config)
        model.set_train(False)
        return model
    
    @pytest.fixture
    def test_input(self):
        """创建测试输入"""
        batch_size = 2
        seq_length = 10
        return np.random.randint(0, 1000, (batch_size, seq_length))
    
    def test_output_shape_consistency(self, pytorch_model, mindspore_model, test_input):
        """测试输出形状一致性"""
        # PyTorch 前向传播
        pt_input = torch.from_numpy(test_input)
        with torch.no_grad():
            pt_output = pytorch_model(pt_input)
        
        # MindSpore 前向传播
        ms_input = mindspore.Tensor(test_input)
        ms_output = mindspore_model(ms_input)
        
        # 比较形状
        if hasattr(pt_output, "last_hidden_state") and hasattr(ms_output, "last_hidden_state"):
            pt_shape = pt_output.last_hidden_state.shape
            ms_shape = ms_output.last_hidden_state.shape
            
            assert pt_shape == ms_shape, f"Shape mismatch: PyTorch {{pt_shape}} vs MindSpore {{ms_shape}}"
    
    def test_output_dtype_consistency(self, pytorch_model, mindspore_model, test_input):
        """测试输出数据类型一致性"""
        # PyTorch 前向传播
        pt_input = torch.from_numpy(test_input)
        with torch.no_grad():
            pt_output = pytorch_model(pt_input)
        
        # MindSpore 前向传播
        ms_input = mindspore.Tensor(test_input)
        ms_output = mindspore_model(ms_input)
        
        # 比较数据类型
        if hasattr(pt_output, "last_hidden_state") and hasattr(ms_output, "last_hidden_state"):
            pt_dtype = str(pt_output.last_hidden_state.dtype)
            ms_dtype = str(ms_output.last_hidden_state.dtype)
            
            # 映射数据类型
            dtype_mapping = {{"torch.float32": "Float32", "mindspore.float32": "Float32"}}
            pt_dtype_normalized = dtype_mapping.get(pt_dtype, pt_dtype)
            ms_dtype_normalized = dtype_mapping.get(ms_dtype, ms_dtype)
            
            assert pt_dtype_normalized == ms_dtype_normalized, \\
                f"Dtype mismatch: PyTorch {{pt_dtype}} vs MindSpore {{ms_dtype}}"
    
    def test_numerical_consistency(self, pytorch_model, mindspore_model, test_input):
        """测试数值一致性（最重要！）"""
        # PyTorch 前向传播
        pt_input = torch.from_numpy(test_input.astype(np.float32))
        with torch.no_grad():
            pt_output = pytorch_model(pt_input)
        
        # MindSpore 前向传播
        ms_input = mindspore.Tensor(test_input.astype(np.float32))
        ms_output = mindspore_model(ms_input)
        
        # 比较数值
        if hasattr(pt_output, "last_hidden_state") and hasattr(ms_output, "last_hidden_state"):
            pt_values = pt_output.last_hidden_state.cpu().numpy()
            ms_values = ms_output.last_hidden_state.asnumpy()
            
            # 计算差异
            max_diff = np.max(np.abs(pt_values - ms_values))
            mean_diff = np.mean(np.abs(pt_values - ms_values))
            
            # 阈值
            ATOL = 1e-4
            RTOL = 1e-3
            
            # 判断是否一致
            is_close = np.allclose(pt_values, ms_values, atol=ATOL, rtol=RTOL)
            
            if not is_close:
                # 这是一个潜在的 MindSpore bug！
                pytest.fail(
                    f"Numerical inconsistency detected!\\n"
                    f"Max diff: {{max_diff:.6f}}\\n"
                    f"Mean diff: {{mean_diff:.6f}}\\n"
                    f"This may indicate a MindSpore bug or API difference."
                )
            
            # 记录差异（即使通过测试）
            print(f"\\nNumerical consistency check:")
            print(f"  Max diff: {{max_diff:.6e}}")
            print(f"  Mean diff: {{mean_diff:.6e}}")
'''
