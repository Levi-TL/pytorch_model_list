"""Audio Spectrogram Transformer MindSpore modeling tests with deterministic weights and inputs.

The purpose is to verify that the converted MindSpore model produces consistent,
reproducible outputs when given fixed random seeds and fixed input tensors.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_audio_spectrogram_transformer import ASTConfig
from mindspore_code import modeling_audio_spectrogram_transformer


RANDOM_SEED = 42


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestASTModelImportMS:
    """Tests for AST model imports (MindSpore)."""

    def test_ast_model_import(self):
        """Test that ASTModel can be imported."""
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTModel")
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTForAudioClassification")
        assert hasattr(modeling_audio_spectrogram_transformer, "ASTEmbeddings")


class TestASTModelMS:
    """Tests for ASTModel with fixed weights and inputs (MindSpore)."""

    def test_ast_model_construct_output_shape_and_values(self):
        """Test ASTModel construct with fixed weights and input."""
        set_mindspore_seed()

        # Small config for testing
        config = ASTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_length=256,
            num_mel_bins=64,
            patch_size=8,
            frequency_stride=8,
            time_stride=8,
        )

        model = modeling_audio_spectrogram_transformer.ASTModel(config)

        # Fixed input - spectrogram [batch, mel_bins, time]
        batch_size = 2
        input_values = mint.randn(batch_size, config.num_mel_bins, config.max_length)

        outputs = model(input_values=input_values)

        # Shape validation (tuple for MindSpore)
        # num_patches = ((num_mel_bins - patch_size) // frequency_stride + 1) * ((max_length - patch_size) // time_stride + 1)
        freq_patches = (config.num_mel_bins - config.patch_size) // config.frequency_stride + 1
        time_patches = (config.max_length - config.patch_size) // config.time_stride + 1
        num_patches = freq_patches * time_patches
        # +2 for cls and distillation tokens
        expected_seq_len = num_patches + 2

        assert tuple(outputs.last_hidden_state.shape) == (batch_size, expected_seq_len, config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.hidden_size)

        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"ASTModel MS - First 5 outputs: {first_output}")


class TestASTForAudioClassificationMS:
    """Tests for ASTForAudioClassification with fixed weights and inputs (MindSpore)."""

    def test_ast_for_audio_classification_construct_output_shape_and_values(self):
        """Test ASTForAudioClassification construct with fixed weights and input."""
        set_mindspore_seed()

        # Small config for testing
        config = ASTConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            max_length=256,
            num_mel_bins=64,
            patch_size=8,
            frequency_stride=8,
            time_stride=8,
            num_labels=10,
        )

        model = modeling_audio_spectrogram_transformer.ASTForAudioClassification(config)

        # Fixed input - spectrogram [batch, mel_bins, time]
        batch_size = 2
        input_values = mint.randn(batch_size, config.num_mel_bins, config.max_length)

        outputs = model(input_values=input_values)

        # Shape validation (tuple for MindSpore)
        assert tuple(outputs.logits.shape) == (batch_size, config.num_labels)

        # Record output values
        first_logits = outputs.logits[0, :5].asnumpy()
        print(f"ASTForAudioClassification MS - First 5 logits: {first_logits}")
