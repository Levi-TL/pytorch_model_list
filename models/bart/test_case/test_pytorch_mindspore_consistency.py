# BART PyTorch vs MindSpore output consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestBartPyTorchMindSporeConsistency:
    def test_bart_model_output_shape_consistency(self):
        from decoupling_code.configuration_bart import BartConfig
        from decoupling_code import modeling_bart as pt_modeling
        from mindspore_code.configuration_bart import BartConfig as MSBartConfig
        from mindspore_code import modeling_bart as ms_modeling

        config = BartConfig(encoder_layers=2, decoder_layers=2)
        batch_size, seq_len = 2, 10

        pt_model = pt_modeling.BartModel(config)
        pt_model.eval()

        ms_config = MSBartConfig(encoder_layers=2, decoder_layers=2)
        ms_model = ms_modeling.BartModel(ms_config)

        input_ids_pt = torch.randint(0, 1000, (batch_size, seq_len))
        input_ids_ms = mindspore.Tensor(input_ids_pt.numpy(), dtype=mindspore.int32)

        with torch.no_grad():
            pt_out = pt_model(input_ids=input_ids_pt)
        ms_out = ms_model(input_ids=input_ids_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)

    def test_bart_for_conditional_generation_output_shape_consistency(self):
        from decoupling_code.configuration_bart import BartConfig
        from decoupling_code import modeling_bart as pt_modeling
        from mindspore_code.configuration_bart import BartConfig as MSBartConfig
        from mindspore_code import modeling_bart as ms_modeling

        config = BartConfig(encoder_layers=2, decoder_layers=2)
        batch_size, seq_len = 2, 8

        pt_model = pt_modeling.BartForConditionalGeneration(config)
        pt_model.eval()

        ms_config = MSBartConfig(encoder_layers=2, decoder_layers=2)
        ms_model = ms_modeling.BartForConditionalGeneration(ms_config)

        input_ids_pt = torch.randint(0, 1000, (batch_size, seq_len))
        input_ids_ms = mindspore.Tensor(input_ids_pt.numpy(), dtype=mindspore.int32)

        with torch.no_grad():
            pt_out = pt_model(input_ids=input_ids_pt)
        ms_out = ms_model(input_ids=input_ids_ms)

        assert pt_out.logits.shape == tuple(ms_out.logits.shape)
