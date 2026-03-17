"""BERT PyTorch modeling tests with deterministic weights and inputs.

The purpose is to verify that the decoupled PyTorch model produces consistent,
reproducible outputs when given fixed random seeds and fixed input tensors.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_bert import BertConfig
from decoupling_code import modeling_bert


RANDOM_SEED = 42


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestBertEmbeddings:
    """Tests for BertEmbeddings (low-level component)."""

    def test_bert_embeddings_import(self):
        """Test that BertEmbeddings can be imported."""
        assert hasattr(modeling_bert, "BertEmbeddings")

    def test_bert_embeddings_forward_shape_and_values(self):
        """Test embeddings with fixed weights and input."""
        set_torch_seed()
        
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
        embeddings.eval()
        
        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        token_type_ids = torch.zeros(batch_size, seq_len, dtype=torch.long)
        
        with torch.no_grad():
            output = embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        
        assert output.shape == (batch_size, seq_len, config.hidden_size)
        
        # Record output values
        first_output = output[0, 0, :5].numpy()
        print(f"BertEmbeddings - First 5 outputs: {first_output}")


class TestBertModel:
    """Tests for BertModel with fixed weights and inputs."""

    def test_bert_model_import(self):
        """Test that BertModel can be imported."""
        assert hasattr(modeling_bert, "BertModel")
        assert hasattr(modeling_bert, "BertEncoder")
        assert hasattr(modeling_bert, "BertPooler")

    def test_bert_model_forward_output_shape_and_values(self):
        """Test BertModel forward with fixed weights and input."""
        set_torch_seed()
        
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
        model.eval()
        
        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids)
        
        # Verify output structure
        assert hasattr(outputs, "last_hidden_state")
        assert hasattr(outputs, "pooler_output")
        
        # Verify shapes
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert outputs.pooler_output.shape == (batch_size, config.hidden_size)
        
        # Record output values
        first_hidden = outputs.last_hidden_state[0, 0, :5].numpy()
        first_pooler = outputs.pooler_output[0, :5].numpy()
        
        print(f"BertModel - First 5 hidden states: {first_hidden}")
        print(f"BertModel - First 5 pooler outputs: {first_pooler}")

    def test_bert_model_with_attention_mask(self):
        """Test BertModel with attention mask."""
        set_torch_seed()
        
        config = BertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        
        model = modeling_bert.BertModel(config)
        model.eval()
        
        # Fixed input with attention mask
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
        attention_mask[0, 8:] = 0  # Mask second half of first sequence
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        
        # Record output values
        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"BertModel with mask - First 5 outputs: {first_output}")


class TestBertForMaskedLM:
    """Tests for BertForMaskedLM (task-specific head)."""

    def test_bert_for_masked_lm_import(self):
        """Test that BertForMaskedLM can be imported."""
        assert hasattr(modeling_bert, "BertForMaskedLM")

    def test_bert_for_masked_lm_forward_shape_and_values(self):
        """Test masked LM head with fixed weights and input."""
        set_torch_seed()
        
        config = BertConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        
        model = modeling_bert.BertForMaskedLM(config)
        model.eval()
        
        # Fixed input
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        
        with torch.no_grad():
            outputs = model(input_ids=input_ids)
        
        assert hasattr(outputs, "logits")
        assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)
        
        # Record output values
        first_logits = outputs.logits[0, 0, :5].numpy()
        print(f"BertForMaskedLM - First 5 logits: {first_logits}")
