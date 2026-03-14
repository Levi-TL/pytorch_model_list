# AST PyTorch vs MindSpore consistency tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestASTPyTorchMindSporeConsistency:
    def test_ast_model_output_shape_consistency(self):
        from decoupling_code.configuration_audio_spectrogram_transformer import ASTConfig
        from decoupling_code import modeling_audio_spectrogram_transformer as pt_modeling
        from mindspore_code.configuration_audio_spectrogram_transformer import ASTConfig as MSASTConfig
        from mindspore_code import modeling_audio_spectrogram_transformer as ms_modeling

        config = ASTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_length=128,
            num_mel_bins=64,
            frequency_stride=8,
            time_stride=8,
            patch_size=16,
        )
        batch_size = 2

        pt_model = pt_modeling.ASTModel(config)
        pt_model.eval()

        ms_config = MSASTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_length=128,
            num_mel_bins=64,
            frequency_stride=8,
            time_stride=8,
            patch_size=16,
        )
        ms_model = ms_modeling.ASTModel(ms_config)

        import numpy as np
        input_values_np = np.random.randn(batch_size, config.max_length, config.num_mel_bins).astype("float32")

        input_values_pt = torch.from_numpy(input_values_np)
        input_values_ms = mindspore.Tensor(input_values_np)

        with torch.no_grad():
            pt_out = pt_model(input_values=input_values_pt)
        ms_out = ms_model(input_values=input_values_ms)

        assert pt_out.last_hidden_state.shape == tuple(ms_out.last_hidden_state.shape)
        assert pt_out.pooler_output.shape == tuple(ms_out.pooler_output.shape)
