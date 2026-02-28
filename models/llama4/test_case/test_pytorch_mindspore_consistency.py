# Copyright 2025 The LLAMA4 and HuggingFace Inc. team. All rights reserved.
# PyTorch 与 MindSpore 解耦/转换代码的数值一致性测试（mindspore 可选依赖，未安装则跳过）

import sys
import os

import pytest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# PyTorch 侧
from decoupling_code.configuration_llama4 import Llama4TextConfig
from decoupling_code import modeling_llama4 as pt_modeling

# MindSpore 可选
try:
    import mindspore
    import mindspore.mint as mint
    from mindspore import Parameter
    HAS_MINDSPORE = True
except ImportError:
    HAS_MINDSPORE = False


@pytest.mark.skipif(not HAS_MINDSPORE, reason="mindspore not installed")
class TestRMSNormConsistency:
    """同一输入与权重下，PyTorch 与 MindSpore Llama4TextRMSNorm 输出一致性。"""

    def test_llama4_text_rms_norm_same_input_same_weight(self):
        hidden_size = 32
        batch_size, seq_len = 2, 8
        eps = 1e-5
        rng = np.random.default_rng(42)
        x_np = rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32)
        weight_np = rng.standard_normal(hidden_size).astype(np.float32)

        # PyTorch
        import torch
        pt_layer = pt_modeling.Llama4TextRMSNorm(hidden_size, eps=eps)
        pt_layer.weight.data = torch.from_numpy(weight_np.copy())
        pt_layer.eval()
        x_pt = torch.from_numpy(x_np.copy())
        with torch.no_grad():
            out_pt = pt_layer(x_pt)
        out_pt_np = out_pt.numpy()

        # MindSpore（需在 test 内导入，以便 skip 时不触发 import 错误）
        from mindspore_code.modeling_llama4 import Llama4TextRMSNorm as MSRMSNorm
        ms_layer = MSRMSNorm(hidden_size, eps=eps)
        ms_layer.weight.set_data(mint.Tensor(weight_np.copy()))
        x_ms = mint.Tensor(x_np.copy())
        out_ms = ms_layer(x_ms)
        out_ms_np = out_ms.asnumpy() if hasattr(out_ms, "asnumpy") else np.array(out_ms)

        np.testing.assert_allclose(out_pt_np, out_ms_np, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_MINDSPORE, reason="mindspore not installed")
class TestL2NormConsistency:
    """同一输入下，PyTorch 与 MindSpore Llama4TextL2Norm 输出一致性（无权重）。"""

    def test_llama4_text_l2_norm_same_input(self):
        batch_size, seq_len, hidden_size = 2, 8, 32
        eps = 1e-6
        rng = np.random.default_rng(43)
        x_np = rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32)

        import torch
        pt_layer = pt_modeling.Llama4TextL2Norm(eps=eps)
        pt_layer.eval()
        x_pt = torch.from_numpy(x_np.copy())
        with torch.no_grad():
            out_pt = pt_layer(x_pt)
        out_pt_np = out_pt.numpy()

        from mindspore_code.modeling_llama4 import Llama4TextL2Norm as MSL2Norm
        ms_layer = MSL2Norm(eps=eps)
        x_ms = mint.Tensor(x_np.copy())
        out_ms = ms_layer(x_ms)
        out_ms_np = out_ms.asnumpy() if hasattr(out_ms, "asnumpy") else np.array(out_ms)

        np.testing.assert_allclose(out_pt_np, out_ms_np, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(not HAS_MINDSPORE, reason="mindspore not installed")
class TestMLPConsistency:
    """同一输入与权重下，PyTorch 与 MindSpore Llama4TextMLP 输出一致性。"""

    def test_llama4_text_mlp_same_input_same_weight(self):
        hidden_size, intermediate_size = 64, 128
        batch_size, seq_len = 2, 8
        rng = np.random.default_rng(44)
        x_np = rng.standard_normal((batch_size, seq_len, hidden_size)).astype(np.float32)
        config = Llama4TextConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            hidden_act="silu",
        )

        import torch
        pt_layer = pt_modeling.Llama4TextMLP(config)
        # 固定权重以便对比
        torch.nn.init.normal_(pt_layer.gate_proj.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(pt_layer.up_proj.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(pt_layer.down_proj.weight, mean=0.0, std=0.02)
        pt_layer.eval()
        x_pt = torch.from_numpy(x_np.copy())
        with torch.no_grad():
            out_pt = pt_layer(x_pt)
        out_pt_np = out_pt.numpy()

        from mindspore_code.modeling_llama4 import Llama4TextMLP as MSMLP
        ms_layer = MSMLP(config)
        # 同步权重
        gw = pt_layer.gate_proj.weight.detach().numpy()
        uw = pt_layer.up_proj.weight.detach().numpy()
        dw = pt_layer.down_proj.weight.detach().numpy()
        ms_layer.gate_proj.weight.set_data(mint.Tensor(gw))
        ms_layer.up_proj.weight.set_data(mint.Tensor(uw))
        ms_layer.down_proj.weight.set_data(mint.Tensor(dw))
        x_ms = mint.Tensor(x_np.copy())
        out_ms = ms_layer(x_ms)
        out_ms_np = out_ms.asnumpy() if hasattr(out_ms, "asnumpy") else np.array(out_ms)

        np.testing.assert_allclose(out_pt_np, out_ms_np, rtol=1e-3, atol=1e-3)
