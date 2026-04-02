"""ALBERT PyTorch modeling tests.

Tests for the decoupled PyTorch ALBERT model with fixed seed for reproducibility.
"""

import sys
import os

import pytest

pytestmark = pytest.mark.pytorch

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_albert import AlbertConfig
from decoupling_code import modeling_albert


RANDOM_SEED = 42


def set_torch_seed(seed=RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TestAlbertModelingImport:
    """Test that model classes can be imported."""

    def test_import_albert_model(self):
        """Test AlbertModel can be imported."""
        assert hasattr(modeling_albert, "AlbertModel")

    def test_import_albert_for_masked_lm(self):
        """Test AlbertForMaskedLM can be imported."""
        assert hasattr(modeling_albert, "AlbertForMaskedLM")

    def test_import_albert_for_pre_training(self):
        """Test AlbertForPreTraining can be imported."""
        assert hasattr(modeling_albert, "AlbertForPreTraining")

    def test_import_albert_for_sequence_classification(self):
        """Test AlbertForSequenceClassification can be imported."""
        assert hasattr(modeling_albert, "AlbertForSequenceClassification")

    def test_import_albert_for_token_classification(self):
        """Test AlbertForTokenClassification can be imported."""
        assert hasattr(modeling_albert, "AlbertForTokenClassification")

    def test_import_albert_for_question_answering(self):
        """Test AlbertForQuestionAnswering can be imported."""
        assert hasattr(modeling_albert, "AlbertForQuestionAnswering")

    def test_import_albert_for_multiple_choice(self):
        """Test AlbertForMultipleChoice can be imported."""
        assert hasattr(modeling_albert, "AlbertForMultipleChoice")

    def test_import_albert_embeddings(self):
        """Test AlbertEmbeddings can be imported."""
        assert hasattr(modeling_albert, "AlbertEmbeddings")


class TestAlbertEmbeddings:
    """PyTorch tests for AlbertEmbeddings with fixed seed."""

    def test_albert_embeddings_forward_output_shape(self):
        """Test AlbertEmbeddings forward pass with deterministic input."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.1,
        )
        embeddings = modeling_albert.AlbertEmbeddings(config)
        embeddings.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            output = embeddings(input_ids)

        assert output.shape == (batch_size, seq_len, config.embedding_size)

        first_output = output[0, 0, :5].numpy()
        print(f"AlbertEmbeddings - First 5 outputs: {first_output}")

    def test_albert_embeddings_with_token_type_ids(self):
        """Test AlbertEmbeddings with token type ids."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            hidden_dropout_prob=0.1,
        )
        embeddings = modeling_albert.AlbertEmbeddings(config)
        embeddings.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        token_type_ids = torch.randint(0, config.type_vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            output = embeddings(input_ids, token_type_ids=token_type_ids)

        assert output.shape == (batch_size, seq_len, config.embedding_size)


class TestAlbertModel:
    """PyTorch tests for AlbertModel with fixed seed."""

    def test_albert_model_forward_output_shape(self):
        """Test AlbertModel forward pass with deterministic input."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
        )
        model = modeling_albert.AlbertModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)
        assert outputs.pooler_output.shape == (batch_size, config.hidden_size)

        first_output = outputs.last_hidden_state[0, 0, :5].numpy()
        print(f"AlbertModel - First 5 outputs: {first_output}")

    def test_albert_model_with_attention_mask(self):
        """Test AlbertModel with attention mask."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
        )
        model = modeling_albert.AlbertModel(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.float32)
        attention_mask[0, 8:] = 0

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)

        assert outputs.last_hidden_state.shape == (batch_size, seq_len, config.hidden_size)


class TestAlbertForMaskedLM:
    """PyTorch tests for AlbertForMaskedLM with fixed seed."""

    def test_albert_for_masked_lm_forward_output_shape(self):
        """Test AlbertForMaskedLM forward pass."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
        )
        model = modeling_albert.AlbertForMaskedLM(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.logits.shape == (batch_size, seq_len, config.vocab_size)

        first_output = outputs.logits[0, 0, :5].numpy()
        print(f"AlbertForMaskedLM - First 5 outputs: {first_output}")


class TestAlbertForSequenceClassification:
    """PyTorch tests for AlbertForSequenceClassification with fixed seed."""

    def test_albert_for_sequence_classification_forward_output_shape(self):
        """Test AlbertForSequenceClassification forward pass."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            num_labels=3,
        )
        model = modeling_albert.AlbertForSequenceClassification(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.logits.shape == (batch_size, config.num_labels)


class TestAlbertForTokenClassification:
    """PyTorch tests for AlbertForTokenClassification with fixed seed."""

    def test_albert_for_token_classification_forward_output_shape(self):
        """Test AlbertForTokenClassification forward pass."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            num_labels=9,
        )
        model = modeling_albert.AlbertForTokenClassification(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.logits.shape == (batch_size, seq_len, config.num_labels)


class TestAlbertForQuestionAnswering:
    """PyTorch tests for AlbertForQuestionAnswering with fixed seed."""

    def test_albert_for_question_answering_forward_output_shape(self):
        """Test AlbertForQuestionAnswering forward pass."""
        set_torch_seed()

        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            inner_group_num=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
            layer_norm_eps=1e-12,
            num_labels=2,
        )
        model = modeling_albert.AlbertForQuestionAnswering(config)
        model.eval()

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs.start_logits.shape == (batch_size, seq_len)
        assert outputs.end_logits.shape == (batch_size, seq_len)


class TestAlbertComponents:
    """Test individual components."""

    def test_albert_attention(self):
        """Test AlbertAttention."""
        set_torch_seed()

        config = AlbertConfig(
            hidden_size=128,
            num_attention_heads=4,
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.0,
            layer_norm_eps=1e-12,
        )
        attention = modeling_albert.AlbertAttention(config)
        attention.eval()

        batch_size, seq_len, hidden_size = 2, 16, 128
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)

        with torch.no_grad():
            attn_output, _ = attention(hidden_states)

        assert attn_output.shape == (batch_size, seq_len, hidden_size)

    def test_albert_layer(self):
        """Test AlbertLayer."""
        set_torch_seed()

        config = AlbertConfig(
            hidden_size=128,
            num_attention_heads=4,
            intermediate_size=256,
            hidden_act="gelu_new",
            attention_probs_dropout_prob=0.0,
            hidden_dropout_prob=0.0,
            layer_norm_eps=1e-12,
        )
        layer = modeling_albert.AlbertLayer(config)
        layer.eval()

        batch_size, seq_len, hidden_size = 2, 16, 128
        hidden_states = torch.randn(batch_size, seq_len, hidden_size)

        with torch.no_grad():
            output = layer(hidden_states)

        assert output.shape == (batch_size, seq_len, hidden_size)


class TestAlbertConfig:
    """Test AlbertConfig."""

    def test_config_creation(self):
        """Test creating config with small values."""
        config = AlbertConfig(
            vocab_size=1000,
            embedding_size=64,
            hidden_size=128,
            num_hidden_layers=4,
            num_hidden_groups=1,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 128
        assert config.num_hidden_layers == 4
