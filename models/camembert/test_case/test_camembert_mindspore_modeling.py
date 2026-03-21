"""Tests for CamemBERT MindSpore implementation."""

import sys
import os
import pytest

# Check if MindSpore is available
mindspore_available = False
try:
    import mindspore
    from mindspore import Tensor, nn, mint, context
    from mindspore import dtype as mstype
    mindspore_available = True
except ImportError:
    pass

# Add mindspore_code to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'mindspore_code'))

if mindspore_available:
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

    # Set context
    context.set_context(mode=context.GRAPH_MODE, device_target="CPU")


def skip_if_no_mindspore(func):
    """Decorator to skip tests if MindSpore is not available."""
    return pytest.mark.skipif(not mindspore_available, reason="MindSpore not available")(func)


@pytest.mark.mindspore
class TestCamembertConfig:
    """Tests for CamembertConfig."""

    @skip_if_no_mindspore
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

    @skip_if_no_mindspore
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


@pytest.mark.mindspore
class TestCamembertEmbeddings:
    """Tests for CamembertEmbeddings."""

    @skip_if_no_mindspore
    def test_embeddings_forward(self):
        config = CamembertConfig(hidden_size=256, vocab_size=1000)
        embeddings = CamembertEmbeddings(config)

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)

        output = embeddings(input_ids)

        assert output.shape == (batch_size, seq_length, config.hidden_size)

    @skip_if_no_mindspore
    def test_embeddings_with_position_ids(self):
        config = CamembertConfig(hidden_size=256)
        embeddings = CamembertEmbeddings(config)

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)
        position_ids = mint.arange(seq_length).expand_dims(0).broadcast_to((batch_size, seq_length))

        output = embeddings(input_ids, position_ids=position_ids)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.mindspore
class TestCamembertSelfAttention:
    """Tests for CamembertSelfAttention."""

    @skip_if_no_mindspore
    def test_attention_forward(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4)
        attention = CamembertSelfAttention(config)

        batch_size = 2
        seq_length = 16
        hidden_states = mint.randn(batch_size, seq_length, config.hidden_size)

        output, attn_probs = attention(hidden_states)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.mindspore
class TestCamembertAttention:
    """Tests for CamembertAttention."""

    @skip_if_no_mindspore
    def test_attention_forward(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4)
        attention = CamembertAttention(config)

        batch_size = 2
        seq_length = 16
        hidden_states = mint.randn(batch_size, seq_length, config.hidden_size)

        output, attn_probs = attention(hidden_states)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.mindspore
class TestCamembertLayer:
    """Tests for CamembertLayer."""

    @skip_if_no_mindspore
    def test_layer_forward(self):
        config = CamembertConfig(hidden_size=256, num_attention_heads=4, intermediate_size=512)
        layer = CamembertLayer(config)

        batch_size = 2
        seq_length = 16
        hidden_states = mint.randn(batch_size, seq_length, config.hidden_size)

        output, attn_probs = layer(hidden_states)

        assert output.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.mindspore
class TestCamembertEncoder:
    """Tests for CamembertEncoder."""

    @skip_if_no_mindspore
    def test_encoder_forward(self):
        config = CamembertConfig(
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        encoder = CamembertEncoder(config)

        batch_size = 2
        seq_length = 16
        hidden_states = mint.randn(batch_size, seq_length, config.hidden_size)

        output = encoder(hidden_states)

        assert output.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)


@pytest.mark.mindspore
class TestCamembertModel:
    """Tests for CamembertModel."""

    @skip_if_no_mindspore
    def test_model_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertModel(config)

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)

        output = model(input_ids)

        assert output.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
        assert output.pooler_output is not None

    @skip_if_no_mindspore
    def test_model_forward_with_attention_mask(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertModel(config)

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)
        attention_mask = mint.ones((batch_size, seq_length), mstype.int32)

        output = model(input_ids, attention_mask=attention_mask)

        assert output.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)

    @skip_if_no_mindspore
    def test_model_get_set_embeddings(self):
        config = CamembertConfig(hidden_size=256)
        model = CamembertModel(config)

        embeddings = model.get_input_embeddings()
        assert embeddings is not None


@pytest.mark.mindspore
class TestCamembertForMaskedLM:
    """Tests for CamembertForMaskedLM."""

    @skip_if_no_mindspore
    def test_masked_lm_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertForMaskedLM(config)

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)

        output = model(input_ids)

        assert output.logits.shape == (batch_size, seq_length, config.vocab_size)


@pytest.mark.mindspore
class TestCamembertForSequenceClassification:
    """Tests for CamembertForSequenceClassification."""

    @skip_if_no_mindspore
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

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)

        output = model(input_ids)

        assert output.logits.shape == (batch_size, config.num_labels)


@pytest.mark.mindspore
class TestCamembertForTokenClassification:
    """Tests for CamembertForTokenClassification."""

    @skip_if_no_mindspore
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

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)

        output = model(input_ids)

        assert output.logits.shape == (batch_size, seq_length, config.num_labels)


@pytest.mark.mindspore
class TestCamembertForQuestionAnswering:
    """Tests for CamembertForQuestionAnswering."""

    @skip_if_no_mindspore
    def test_qa_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
            num_labels=2,
        )
        model = CamembertForQuestionAnswering(config)

        batch_size = 2
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, seq_length)), mstype.int32)

        output = model(input_ids)

        assert output.start_logits.shape == (batch_size, seq_length)
        assert output.end_logits.shape == (batch_size, seq_length)


@pytest.mark.mindspore
class TestCamembertForMultipleChoice:
    """Tests for CamembertForMultipleChoice."""

    @skip_if_no_mindspore
    def test_multiple_choice_forward(self):
        config = CamembertConfig(
            vocab_size=1000,
            hidden_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=512,
        )
        model = CamembertForMultipleChoice(config)

        batch_size = 2
        num_choices = 4
        seq_length = 16
        input_ids = Tensor(mindspore.numpy.randint(0, config.vocab_size, (batch_size, num_choices, seq_length)), mstype.int32)

        output = model(input_ids)

        assert output.logits.shape == (batch_size, num_choices)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
