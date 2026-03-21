"""Tests for CamemBERT decoupled implementation."""

import sys
import os
import unittest
import pytest
import torch

# Add decoupling_code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'decoupling_code'))

from configuration_camembert import CamembertConfig
from modeling_camembert import (
    CamembertEmbeddings,
    CamembertSelfAttention,
    CamembertAttention,
    CamembertLayer,
    CamembertEncoder,
    CamembertModel,
    CamembertLMHead,
    CamembertForMaskedLM,
    CamembertForSequenceClassification,
    CamembertForMultipleChoice,
    CamembertForTokenClassification,
    CamembertForQuestionAnswering,
)


@pytest.mark.pytorch
class TestCamembertConfig:
    """Tests for CamembertConfig."""

    def test_default_config(self):
        config = CamembertConfig()
        assert config.vocab_size == 30522
        assert config.hidden_size == 768
        assert config.num_hidden_layers == 12
        assert config.num_attention_heads == 12
        assert config.intermediate_size == 3072
        assert config.hidden_act == "gelu"
        assert config.hidden_dropout_prob == 0.1
        assert config.attention_probs_dropout_prob == 0.1
        assert config.max_position_embeddings == 512
        assert config.type_vocab_size == 2
        assert config.initializer_range == 0.02
        assert config.layer_norm_eps == 1e-12

    def test_custom_config(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=4,
            num_attention_heads=4,
        )
        assert config.vocab_size == 1000
        assert config.hidden_size == 256
        assert config.num_hidden_layers == 4
        assert config.num_attention_heads == 4

    def test_config_to_dict(self):
        config = CamembertConfig()
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict)
        assert "vocab_size" in config_dict
        assert "hidden_size" in config_dict


@pytest.mark.pytorch
class TestCamembertEmbeddings:
    """Tests for CamembertEmbeddings."""

    def test_embeddings_forward(self):
        config = CamembertConfig(hidden_size=256, vocab_size=1000)
        embeddings = CamembertEmbeddings(config)
        embeddings.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

        with torch.no_grad():
            output = embeddings(input_ids)

        assert output.shape == (batch_size, seq_length, config.hidden_size)

    def test_embeddings_with_position_ids(self):
        config = CamembertConfig(hidden_size=256)
        embeddings = CamembertEmbeddings(config)
        embeddings.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))
        position_ids = torch.arange(seq_length).unsqueeze(0).expand(batch_size, -1)

        with torch.no_grad():
            output = embeddings(input_ids, position_ids=position_ids)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.pytorch
class TestCamembertSelfAttention:
    """Tests for CamembertSelfAttention."""

    def test_attention_forward(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4)
        attention = CamembertSelfAttention(config)
        attention.eval()

        batch_size = 2
        seq_length = 16
        hidden_states = torch.randn(batch_size, seq_length, config.hidden_size)

        with torch.no_grad():
            output, attn_probs = attention(hidden_states)

        assert output.shape == (batch_size, seq_length, config.hidden_size)
        if attn_probs is not None:
            assert attn_probs.shape[0] == batch_size
            assert attn_probs.shape[1] == config.num_attention_heads


@pytest.mark.pytorch
class TestCamembertAttention:
    """Tests for CamembertAttention."""

    def test_attention_forward(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4)
        attention = CamembertAttention(config)
        attention.eval()

        batch_size = 2
        seq_length = 16
        hidden_states = torch.randn(batch_size, seq_length, config.hidden_size)

        with torch.no_grad():
            output, attn_probs = attention(hidden_states)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.pytorch
class TestCamembertLayer:
    """Tests for CamembertLayer."""

    def test_layer_forward(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4, intermediate_size=512)
        layer = CamembertLayer(config)
        layer.eval()

        batch_size = 2
        seq_length = 16
        hidden_states = torch.randn(batch_size, seq_length, config.hidden_size)

        with torch.no_grad():
            output, attn_probs = layer(hidden_states)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.pytorch
class TestCamembertEncoder:
    """Tests for CamembertEncoder."""

    def test_encoder_forward(self):
        config = CamembertConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        encoder = CamembertEncoder(config)
        encoder.eval()

        batch_size = 2
        seq_length = 16
        hidden_states = torch.randn(batch_size, seq_length, config.hidden_size)

        with torch.no_grad():
            output = encoder(hidden_states)

        assert output.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.pytorch
class TestCamembertModel:
    """Tests for CamembertModel."""

    def test_model_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertModel(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

        with torch.no_grad():
            output = model(input_ids)

        assert output.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
        assert output.pooler_output is not None

    def test_model_forward_with_attention_mask(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertModel(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))
        attention_mask = torch.ones(batch_size, seq_length)
        attention_mask[:, -2:] = 0  # Mask last 2 tokens

        with torch.no_grad():
            output = model(input_ids, attention_mask=attention_mask)

        assert output.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)

    def test_model_get_set_embeddings(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4, num_hidden_layers=2)
        model = CamembertModel(config)

        embeddings = model.get_input_embeddings()
        assert embeddings is not None

        new_embeddings = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        model.set_input_embeddings(new_embeddings)
        assert model.get_input_embeddings() is new_embeddings


@pytest.mark.pytorch
class TestCamembertForMaskedLM:
    """Tests for CamembertForMaskedLM."""

    def test_masked_lm_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertForMaskedLM(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

        with torch.no_grad():
            output = model(input_ids)

        assert output.logits.shape == (batch_size, seq_length, config.vocab_size)

    def test_masked_lm_with_labels(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertForMaskedLM(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))
        labels = torch.randint(0, config.vocab_size, (batch_size, seq_length))
        labels[labels == 0] = -100  # Ignore some tokens

        output = model(input_ids, labels=labels)
        assert output.loss is not None
        assert output.logits.shape == (batch_size, seq_length, config.vocab_size)


@pytest.mark.pytorch
class TestCamembertForSequenceClassification:
    """Tests for CamembertForSequenceClassification."""

    def test_sequence_classification_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            num_labels=3,
        )
        model = CamembertForSequenceClassification(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

        with torch.no_grad():
            output = model(input_ids)

        assert output.logits.shape == (batch_size, config.num_labels)

    def test_sequence_classification_with_labels(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            num_labels=3,
        )
        model = CamembertForSequenceClassification(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))
        labels = torch.randint(0, config.num_labels, (batch_size,))

        output = model(input_ids, labels=labels)
        assert output.loss is not None
        assert output.logits.shape == (batch_size, config.num_labels)


@pytest.mark.pytorch
class TestCamembertForTokenClassification:
    """Tests for CamembertForTokenClassification."""

    def test_token_classification_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            num_labels=9,
        )
        model = CamembertForTokenClassification(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

        with torch.no_grad():
            output = model(input_ids)

        assert output.logits.shape == (batch_size, seq_length, config.num_labels)


@pytest.mark.pytorch
class TestCamembertForQuestionAnswering:
    """Tests for CamembertForQuestionAnswering."""

    def test_qa_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            num_labels=2,  # start and end
        )
        model = CamembertForQuestionAnswering(config)
        model.eval()

        batch_size = 2
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_length))

        with torch.no_grad():
            output = model(input_ids)

        assert output.start_logits.shape == (batch_size, seq_length)
        assert output.end_logits.shape == (batch_size, seq_length)


@pytest.mark.pytorch
class TestCamembertForMultipleChoice:
    """Tests for CamembertForMultipleChoice."""

    def test_multiple_choice_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertForMultipleChoice(config)
        model.eval()

        batch_size = 2
        num_choices = 4
        seq_length = 16
        input_ids = torch.randint(0, config.vocab_size, (batch_size, num_choices, seq_length))

        with torch.no_grad():
            output = model(input_ids)

        assert output.logits.shape == (batch_size, num_choices)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
