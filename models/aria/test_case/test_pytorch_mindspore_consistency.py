# Aria PyTorch vs MindSpore output shape consistency

import sys
import os
import numpy as np

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pt_text_config():
    from decoupling_code.configuration_aria import AriaTextConfig
    return AriaTextConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_num_experts=4,
        moe_topk=2,
    )


def _ms_text_config():
    from mindspore_code.configuration_aria import AriaTextConfig
    return AriaTextConfig(
        vocab_size=1000,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        moe_num_experts=4,
        moe_topk=2,
    )


class TestAriaPyTorchMindSporeConsistency:
    def test_aria_text_model_output_shape_consistency(self):
        from decoupling_code import modeling_aria as pt_modeling
        from mindspore_code import modeling_aria as ms_modeling

        pt_config = _pt_text_config()
        pt_model = pt_modeling.AriaTextModel(pt_config)
        pt_model.eval()

        ms_config = _ms_text_config()
        ms_model = ms_modeling.AriaTextModel(ms_config)

        np.random.seed(42)
        x_np = np.random.randint(0, 1000, (2, 8))
        x_pt = torch.tensor(x_np, dtype=torch.long)
        x_ms = mindspore.Tensor(x_np.astype(np.int32))

        with torch.no_grad():
            pt_out = pt_model(input_ids=x_pt, use_cache=False)
        ms_out = ms_model(input_ids=x_ms, use_cache=False)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)

    def test_aria_model_text_only_output_shape_consistency(self):
        from decoupling_code.configuration_aria import AriaConfig
        from decoupling_code import modeling_aria as pt_modeling
        from mindspore_code.configuration_aria import AriaConfig as MSConfig
        from mindspore_code import modeling_aria as ms_modeling

        pt_config = AriaConfig(text_config=_pt_text_config())
        pt_model = pt_modeling.AriaModel(pt_config)
        pt_model.eval()

        ms_config = MSConfig(text_config=_ms_text_config())
        ms_model = ms_modeling.AriaModel(ms_config)

        np.random.seed(42)
        x_np = np.random.randint(0, 1000, (2, 8))
        x_pt = torch.tensor(x_np, dtype=torch.long)
        x_ms = mindspore.Tensor(x_np.astype(np.int32))

        with torch.no_grad():
            pt_out = pt_model(input_ids=x_pt, use_cache=False)
        ms_out = ms_model(input_ids=x_ms, use_cache=False)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
