# AFMoE PyTorch vs MindSpore output shape consistency

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestAfmoePyTorchMindSporeConsistency:
    def test_afmoe_model_output_shape_consistency(self):
        from decoupling_code.configuration_afmoe import AfmoeConfig
        from decoupling_code import modular_afmoe as pt_modeling
        from mindspore_code.configuration_afmoe import AfmoeConfig as MSConfig
        from mindspore_code import modular_afmoe as ms_modeling

        config = AfmoeConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            num_shared_experts=1,
        )
        pt_model = pt_modeling.AfmoeModel(config)
        pt_model.eval()

        ms_config = MSConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_dense_layers=1,
            num_shared_experts=1,
        )
        ms_model = ms_modeling.AfmoeModel(ms_config)

        import numpy as np
        np.random.seed(42)
        x_np = np.random.randint(0, 1000, (2, 8))
        x_pt = torch.tensor(x_np, dtype=torch.long)
        x_ms = mindspore.Tensor(x_np.astype(np.int32))

        with torch.no_grad():
            pt_out = pt_model(input_ids=x_pt, use_cache=False)
        ms_out = ms_model(input_ids=x_ms, use_cache=False)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
