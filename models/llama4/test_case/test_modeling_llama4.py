# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
# 解耦 modeling 的导入与前向输出 shape 验证（设计文档：测试用例扩展）

import sys
import os

import pytest
import torch

# 与 test_llama4.py 一致，保证可导入 decoupling_code
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_llama4 import Llama4TextConfig
from decoupling_code import modeling_llama4


class TestModelingImport:
    def test_import_modeling_llama4(self):
        assert hasattr(modeling_llama4, "Llama4TextModel")
        assert hasattr(modeling_llama4, "Llama4ForCausalLM")
        assert hasattr(modeling_llama4, "Llama4ForConditionalGeneration")

    def test_llama4_text_model_forward_output_shape(self):
        """最小配置下 Llama4TextModel 前向，校验 last_hidden_state shape。"""
        config = Llama4TextConfig(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            intermediate_size=128,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        model = modeling_llama4.Llama4TextModel(config)
        model.eval()
        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        with torch.no_grad():
            out = model(input_ids=input_ids)
        assert hasattr(out, "last_hidden_state")
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
