# AST MindSpore modeling import and construct output shape tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_audio_spectrogram_transformer import ASTConfig
from mindspore_code import modeling_audio_spectrogram_transformer


class TestASTMindSporeModeling:
    def test_import_modeling(self):
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTModel")
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTForAudioClassification")
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTPreTrainedModel")

    def test_ast_model_construct_output_shape(self):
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
        model = modeling_audio_spectrogram_transformer.ASTModel(config)
        batch_size = 2
        input_values = mint.randn((batch_size, config.max_length, config.num_mel_bins))
        out = model(input_values=input_values)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape[0] == batch_size
        assert out.pooler_output.shape == (batch_size, config.hidden_size)

    def test_ast_for_audio_classification_construct_output_shape(self):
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
            num_labels=10,
        )
        model = modeling_audio_spectrogram_transformer.ASTForAudioClassification(config)
        batch_size = 2
        input_values = mint.randn((batch_size, config.max_length, config.num_mel_bins))
        out = model(input_values=input_values)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, config.num_labels)
