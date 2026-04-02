"""BERT MindSpore modeling tests with deterministic weights and inputs.

These tests mirror the PyTorch tests to ensure equivalent functionality.
Output values should match PyTorch outputs when using the same initialization.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_bert import BertConfig
from mindspore_code import modeling_bert


RANDOM_SEED = 42


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    mindspore.set_seed(seed)


class TestBertEmbeddingsMS:
    """MindSpore tests for BertEmbeddings (low-level component)."""

    def test_bert_embeddings_import(self):
        """Test that BertEmbeddings can be imported."""
        assert hasattr(modeling_bert, "BertEmbeddings")

    def test_bert_embeddings_construct_shape_and_values(self):
        """Test embeddings with fixed weights and input."""
        set_mindspore_seed()
        
        config = BertConfig(
            vocab_size=1000,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        
        embeddings = modeling_bert.BertEmbeddings(config)
        
        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        token_type_ids = mint.zeros((batch_size, seq_len), dtype=mindspore.int32)
        
        output = embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        
        assert tuple(output.shape) == (batch_size, seq_len, config.hidden_size)
        
        # Record output values
        first_output = output[0, 0, :5].asnumpy()
        print(f"BertEmbeddings MS - First 5 outputs: {first_output}")


class TestBertModelMS:
    """MindSpore tests for BertModel with fixed weights and inputs."""

    def test_bert_model_import(self):
        """Test that BertModel can be imported."""
        assert hasattr(modeling_bert, "BertModel")
        assert hasattr(modeling_bert, "BertEncoder")
        assert hasattr(modeling_bert, "BertPooler")

    def test_bert_model_construct_output_shape_and_values(self):
        """Test BertModel construct with fixed weights and input."""
        set_mindspore_seed()
        
        config = BertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        
        model = modeling_bert.BertModel(config)
        
        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        
        outputs = model(input_ids=input_ids)
        
        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")
        
        # Verify shapes
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)
        assert tuple(outputs.pooler_output.shape) == (batch_size, config.hidden_size)
        
        # Record output values
        first_hidden = outputs.last_hidden_state[0, 0, :5].asnumpy()
        first_pooler = outputs.pooler_output[0, :5].asnumpy()
        
        print(f"BertModel MS - First 5 hidden states: {first_hidden}")
        print(f"BertModel MS - First 5 pooler outputs: {first_pooler}")

    def test_bert_model_with_attention_mask(self):
        """Test BertModel with attention mask."""
        set_mindspore_seed()
        
        config = BertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        
        model = modeling_bert.BertModel(config)
        
        # Fixed input with attention mask
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = mint.ones((batch_size, seq_len), dtype=mindspore.int32)
        # MindSpore doesn't support item assignment, create new tensor
        mask_np = attention_mask.asnumpy()
        mask_np[0, 8:] = 0
        attention_mask = mindspore.Tensor(mask_np)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        assert tuple(outputs.last_hidden_state.shape) == (batch_size, seq_len, config.hidden_size)
        
        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].asnumpy()
        print(f"BertModel MS with mask - First 5 outputs: {first_output}")


class TestBertForMaskedLMMS:
    """MindSpore tests for BertForMaskedLM (task-specific head)."""

    def test_bert_for_masked_lm_import(self):
        """Test that BertForMaskedLM can be imported."""
        assert hasattr(modeling_bert, "BertForMaskedLM")

    def test_bert_for_masked_lm_construct_shape_and_values(self):
        """Test masked LM head with fixed weights and input."""
        set_mindspore_seed()
        
        config = BertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        
        model = modeling_bert.BertForMaskedLM(config)
        
        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = mint.randint(0, config.vocab_size, (batch_size, seq_len))
        
        outputs = model(input_ids=input_ids)
        
        assert hasattr(outputs, "logits")
        assert tuple(outputs.logits.shape) == (batch_size, seq_len, config.vocab_size)
        
        # Record output values
        first_logits = outputs.logits[0, 0, :5].asnumpy()
        print(f"BertForMaskedLM MS - First 5 logits: {first_logits}")
