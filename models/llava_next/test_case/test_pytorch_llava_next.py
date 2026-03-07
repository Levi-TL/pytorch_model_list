"""PyTorch llava_next 模型测试"""

import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "decoupling_code"))

from modeling_llava_next import LlavaNextModelOutputWithPast
from configuration_llava_next import LlavaNextConfig


@pytest.mark.pytorch
class TestPyTorchLlavaNextModelOutputWithPast:
    """测试 PyTorch 版本的 LlavaNextModelOutputWithPast"""
    
    @pytest.fixture
    def config(self):
        """创建测试配置"""
        return LlavaNextConfig()
    
    @pytest.fixture
    def model(self, config):
        """创建测试模型"""
        model = LlavaNextModelOutputWithPast(config)
        model.eval()
        return model
    
    def test_model_initialization(self, model):
        """测试模型初始化"""
        assert model is not None
        assert isinstance(model, LlavaNextModelOutputWithPast)
    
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
