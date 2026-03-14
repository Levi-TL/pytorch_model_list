# AST decoupling modeling import and forward output shape tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_audio_spectrogram_transformer import ASTConfig
from decoupling_code import modeling_audio_spectrogram_transformer


class TestASTModelingImport:
    def test_import_modeling(self):
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTModel")
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTForAudioClassification")
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTPreTrainedModel")

    def test_ast_model_forward_output_shape(self):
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
        model.eval()
        batch_size = 2
        input_values = torch.randn(batch_size, config.max_length, config.num_mel_bins)
        with torch.no_grad():
            out = model(input_values=input_values)
        assert hasattr(out, "last_hidden_state")
        assert hasattr(out, "pooler_output")
        assert out.last_hidden_state.shape[0] == batch_size
        assert out.pooler_output.shape == (batch_size, config.hidden_size)

    def test_ast_for_audio_classification_forward_output_shape(self):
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
        model.eval()
        batch_size = 2
        input_values = torch.randn(batch_size, config.max_length, config.num_mel_bins)
        with torch.no_grad():
            out = model(input_values=input_values)
        assert hasattr(out, "logits")
        assert out.logits.shape == (batch_size, config.num_labels)
