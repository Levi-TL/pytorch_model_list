# BART PyTorch modeling tests

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_bart import BartConfig
from decoupling_code import modeling_bart


RANDOM_SEED = 42


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TestBartModelingImport:
    """Test that all main classes can be imported."""

    def test_import_bart_encoder(self):
        """Test BartEncoder can be imported."""
        assert hasattr(modeling_bart, "BartEncoder")

    def test_import_bart_decoder(self):
        """Test BartDecoder can be imported."""
        assert hasattr(modeling_bart, "BartDecoder")

    def test_import_bart_model(self):
        """Test BartModel can be imported."""
        assert hasattr(modeling_bart, "BartModel")

    def test_import_bart_for_conditional_generation(self):
        """Test BartForConditionalGeneration can be imported."""
        assert hasattr(modeling_bart, "BartForConditionalGeneration")


class TestBartEncoder:
    """Test BART encoder with fixed seed."""

    def test_bart_encoder_forward_output(self):
        """Test BartEncoder forward pass with deterministic input."""
        set_torch_seed()

        config = BartConfig(
            d_model=256,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        model = modeling_bart.BartEncoder(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            out = model(input_ids=input_ids)

        # Shape validation: (batch_size, seq_len, d_model)
        assert out[0].shape == (batch_size, seq_len, config.d_model)

        # Record first few output values
        first_output = out[0][0, 0, :5].numpy()
        print(f"BartEncoder - First 5 outputs: {first_output}")


class TestBartDecoder:
    """Test BART decoder with fixed seed."""

    def test_bart_decoder_forward_output(self):
        """Test BartDecoder forward pass with deterministic input."""
        set_torch_seed()

        config = BartConfig(
            d_model=256,
            decoder_layers=2,
            decoder_attention_heads=4,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        model = modeling_bart.BartDecoder(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            out = model(input_ids=input_ids)

        # Shape validation: (batch_size, seq_len, d_model)
        assert out[0].shape == (batch_size, seq_len, config.d_model)

        # Record first few output values
        first_output = out[0][0, 0, :5].numpy()
        print(f"BartDecoder - First 5 outputs: {first_output}")


class TestBartModel:
    """Test BART model with fixed seed."""

    def test_bart_model_forward_output(self):
        """Test BartModel forward pass with deterministic input."""
        set_torch_seed()

        config = BartConfig(
            d_model=256,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=512,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        model = modeling_bart.BartModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        decoder_input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            out = model(input_ids=input_ids, decoder_input_ids=decoder_input_ids)

        # Shape validation: (batch_size, seq_len, d_model)
        assert out.last_hidden_state.shape == (batch_size, seq_len, config.d_model)

        # Record first few output values
        first_output = out.last_hidden_state[0, 0, :5].numpy()
        print(f"BartModel - First 5 outputs: {first_output}")


class TestBartForConditionalGeneration:
    """Test BART for conditional generation with fixed seed."""

    def test_bart_for_conditional_generation_forward_output(self):
        """Test BartForConditionalGeneration forward pass with deterministic input."""
        set_torch_seed()

        config = BartConfig(
            d_model=256,
            encoder_layers=2,
            decoder_layers=2,
            encoder_attention_heads=4,
            decoder_attention_heads=4,
            encoder_ffn_dim=512,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        model = modeling_bart.BartForConditionalGeneration(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        decoder_input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            out = model(input_ids=input_ids, decoder_input_ids=decoder_input_ids)

        # Shape validation: (batch_size, seq_len, vocab_size)
        assert out.logits.shape == (batch_size, seq_len, config.vocab_size)

        # Record first few output values
        first_output = out.logits[0, 0, :5].numpy()
        print(f"BartForConditionalGeneration - First 5 logits: {first_output}")
