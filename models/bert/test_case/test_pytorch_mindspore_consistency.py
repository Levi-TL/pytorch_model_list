# BERT PyTorch vs MindSpore consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestBertPyTorchMindSporeConsistency:
    def test_bert_model_output_shape_consistency(self):
        from decoupling_code.configuration_bert import BertConfig
        from decoupling_code import modeling_bert as pt_modeling
        from mindspore_code.configuration_bert import BertConfig as MSBertConfig
        from mindspore_code import modeling_bert as ms_modeling

        config = BertConfig(hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512)
        batch_size, seq_len = 2, 16

        pt_model = pt_modeling.BertModel(config)
        pt_model.eval()

        ms_config = MSBertConfig(hidden_size=256, num_hidden_layers=2, num_attention_heads=4, intermediate_size=512)
        ms_model = ms_modeling.BertModel(ms_config)

        input_ids_pt = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        input_ids_ms = mindspore.Tensor(input_ids_pt.detach().numpy().astype("int32"))

        with torch.no_grad():
            pt_out = pt_model(input_ids=input_ids_pt)
        ms_out = ms_model(input_ids=input_ids_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)
