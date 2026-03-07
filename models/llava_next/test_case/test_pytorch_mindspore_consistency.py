"""PyTorch 与 MindSpore 一致性对比测试"""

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
        from decoupling_code.modeling_llava_next import LlavaNextModelOutputWithPast as PyTorchModel
        from decoupling_code.configuration_llava_next import LlavaNextConfig
        
        config = LlavaNextConfig()
        model = PyTorchModel(config)
        model.eval()
        return model
    
    @pytest.fixture
    def mindspore_model(self):
        """创建 MindSpore 模型"""
        from mindspore_code.modeling_llava_next import LlavaNextModelOutputWithPast as MindSporeModel
        from mindspore_code.configuration_llava_next import LlavaNextConfig
        
        config = LlavaNextConfig()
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
            
            assert pt_shape == ms_shape, f"Shape mismatch: PyTorch {pt_shape} vs MindSpore {ms_shape}"
    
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
            dtype_mapping = {"torch.float32": "Float32", "mindspore.float32": "Float32"}
            pt_dtype_normalized = dtype_mapping.get(pt_dtype, pt_dtype)
            ms_dtype_normalized = dtype_mapping.get(ms_dtype, ms_dtype)
            
            assert pt_dtype_normalized == ms_dtype_normalized, \
                f"Dtype mismatch: PyTorch {pt_dtype} vs MindSpore {ms_dtype}"
    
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
                    f"Numerical inconsistency detected!\n"
                    f"Max diff: {max_diff:.6f}\n"
                    f"Mean diff: {mean_diff:.6f}\n"
                    f"This may indicate a MindSpore bug or API difference."
                )
            
            # 记录差异（即使通过测试）
            print(f"\nNumerical consistency check:")
            print(f"  Max diff: {max_diff:.6e}")
            print(f"  Mean diff: {mean_diff:.6e}")
