# BART MindSpore modeling tests

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_bart import BartConfig
from mindspore_code import modeling_bart


RANDOM_SEED = 42


def set_mindspore_seed(seed=RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestBartModelingImportMS:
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


class TestBartEncoderMS:
    """Test BART encoder with fixed seed."""

    def test_bart_encoder_construct_output(self):
        """Test BartEncoder construct pass with deterministic input."""
        set_mindspore_seed()

        config = BartConfig(
            d_model=256,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        model = modeling_bart.BartEncoder(config)

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        out = model(input_ids=input_ids)

        # Shape validation: (batch_size, seq_len, d_model)
        assert tuple(out[0].shape) == (batch_size, seq_len, config.d_model)

        # Record first few output values
        first_output = out[0][0, 0, :5].asnumpy()
        print(f"BartEncoder MS - First 5 outputs: {first_output}")


class TestBartDecoderMS:
    """Test BART decoder with fixed seed."""

    def test_bart_decoder_construct_output(self):
        """Test BartDecoder construct pass with deterministic input."""
        set_mindspore_seed()

        config = BartConfig(
            d_model=256,
            decoder_layers=2,
            decoder_attention_heads=4,
            decoder_ffn_dim=512,
            vocab_size=1000,
            max_position_embeddings=128,
        )
        model = modeling_bart.BartDecoder(config)

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        out = model(input_ids=input_ids)

        # Shape validation: (batch_size, seq_len, d_model)
        assert tuple(out[0].shape) == (batch_size, seq_len, config.d_model)

        # Record first few output values
        first_output = out[0][0, 0, :5].asnumpy()
        print(f"BartDecoder MS - First 5 outputs: {first_output}")


class TestBartModelMS:
    """Test BART model with fixed seed."""

    def test_bart_model_construct_output(self):
        """Test BartModel construct pass with deterministic input."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        decoder_input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        out = model(input_ids=input_ids, decoder_input_ids=decoder_input_ids)

        # Shape validation: (batch_size, seq_len, d_model)
        assert tuple(out.last_hidden_state.shape) == (batch_size, seq_len, config.d_model)

        # Record first few output values
        first_output = out.last_hidden_state[0, 0, :5].asnumpy()
        print(f"BartModel MS - First 5 outputs: {first_output}")


class TestBartForConditionalGenerationMS:
    """Test BART for conditional generation with fixed seed."""

    def test_bart_for_conditional_generation_construct_output(self):
        """Test BartForConditionalGeneration construct pass with deterministic input."""
        set_mindspore_seed()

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

        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        decoder_input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))

        out = model(input_ids=input_ids, decoder_input_ids=decoder_input_ids)

        # Shape validation: (batch_size, seq_len, vocab_size)
        assert tuple(out.logits.shape) == (batch_size, seq_len, config.vocab_size)

        # Record first few output values
        first_output = out.logits[0, 0, :5].asnumpy()
        print(f"BartForConditionalGeneration MS - First 5 logits: {first_output}")
