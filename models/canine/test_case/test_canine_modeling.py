"""CANINE PyTorch model tests (config + modeling merged)."""

import sys
import os
import pytest
import torch

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_canine import CanineConfig
from decoupling_code import modeling_canine


# ============ Config Tests ============

def test_canine_config_default():
    """Test default configuration values."""
    config = CanineConfig()
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12
    assert config.intermediate_size == 3072
    assert config.hidden_act == "gelu"
    assert config.hidden_dropout_prob == 0.1
    assert config.attention_probs_dropout_prob == 0.1
    assert config.max_position_embeddings == 16384
    assert config.type_vocab_size == 16
    assert config.initializer_range == 0.02
    assert config.layer_norm_eps == 1e-12
    assert config.pad_token_id == 0
    assert config.bos_token_id == 0xE000
    assert config.eos_token_id == 0xE001
    assert config.downsampling_rate == 4
    assert config.upsampling_kernel_size == 4
    assert config.num_hash_functions == 8
    assert config.num_hash_buckets == 16384
    assert config.local_transformer_stride == 128


def test_canine_config_custom():
    """Test custom configuration values."""
    config = CanineConfig(
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=4,
        intermediate_size=1024,
        hidden_act="relu",
        hidden_dropout_prob=0.2,
    )
    assert config.hidden_size == 256
    assert config.num_hidden_layers == 4
    assert config.num_attention_heads == 4
    assert config.intermediate_size == 1024
    assert config.hidden_act == "relu"
    assert config.hidden_dropout_prob == 0.2


def test_canine_config_save_load(tmp_path):
    """Test config save and load."""
    config = CanineConfig(hidden_size=512, num_hidden_layers=6)
    save_dir = tmp_path / "canine_config"
    config.save_pretrained(save_dir)

    loaded_config = CanineConfig.from_pretrained(save_dir)
    assert loaded_config.hidden_size == 512
    assert loaded_config.num_hidden_layers == 6


# ============ Modeling Tests ============

def test_import_modeling_canine():
    """Test that modeling module can be imported and has expected classes."""
    assert hasattr(modeling_canine, "CanineModel")
    assert hasattr(modeling_canine, "CaninePreTrainedModel")
    assert hasattr(modeling_canine, "CanineForSequenceClassification")
    assert hasattr(modeling_canine, "CanineForMultipleChoice")
    assert hasattr(modeling_canine, "CanineForTokenClassification")
    assert hasattr(modeling_canine, "CanineForQuestionAnswering")
    assert hasattr(modeling_canine, "CanineEmbeddings")
    assert hasattr(modeling_canine, "CanineEncoder")
    assert hasattr(modeling_canine, "CanineModelOutputWithPooling")


def test_canine_model_forward():
    """Test CanineModel forward pass."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
    )
    model = modeling_canine.CanineModel(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
    assert outputs.pooler_output.shape == (batch_size, config.hidden_size)


def test_canine_model_with_attention_mask():
    """Test CanineModel with attention mask."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
    )
    model = modeling_canine.CanineModel(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    attention_mask = torch.ones((batch_size, seq_length))
    attention_mask[0, 16:] = 0  # Mask out second half of first sequence

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)

    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)


def test_canine_model_with_token_type_ids():
    """Test CanineModel with token type ids."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
        type_vocab_size=8,
    )
    model = modeling_canine.CanineModel(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    token_type_ids = torch.zeros((batch_size, seq_length), dtype=torch.long)
    token_type_ids[0, 16:] = 1

    with torch.no_grad():
        outputs = model(input_ids, token_type_ids=token_type_ids)

    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)


def test_canine_model_output_hidden_states():
    """Test CanineModel with output_hidden_states=True."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
    )
    model = modeling_canine.CanineModel(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids, output_hidden_states=True)

    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
    assert outputs.hidden_states is not None
    assert len(outputs.hidden_states) > 0


def test_canine_model_output_attentions():
    """Test CanineModel with output_attentions=True."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
    )
    model = modeling_canine.CanineModel(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids, output_attentions=True)

    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
    assert outputs.attentions is not None
    assert len(outputs.attentions) > 0


def test_canine_model_no_pooler():
    """Test CanineModel without pooling layer."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
    )
    model = modeling_canine.CanineModel(config, add_pooling_layer=False)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
    assert outputs.pooler_output is None


def test_canine_embeddings():
    """Test CanineEmbeddings layer."""
    config = CanineConfig(
        hidden_size=128,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        type_vocab_size=8,
    )
    embeddings = modeling_canine.CanineEmbeddings(config)

    batch_size = 2
    seq_length = 16
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    output = embeddings(input_ids)
    assert output.shape == (batch_size, seq_length, config.hidden_size)


def test_characters_to_molecules():
    """Test CharactersToMolecules layer."""
    config = CanineConfig(
        hidden_size=128,
        downsampling_rate=4,
    )
    c2m = modeling_canine.CharactersToMolecules(config)

    batch_size = 2
    char_seq_len = 32
    char_encoding = torch.randn(batch_size, char_seq_len, config.hidden_size)

    output = c2m(char_encoding)
    # Output should be downsampled but with CLS preserved
    expected_mol_seq_len = char_seq_len // config.downsampling_rate
    assert output.shape == (batch_size, expected_mol_seq_len, config.hidden_size)


def test_conv_projection():
    """Test ConvProjection layer."""
    config = CanineConfig(
        hidden_size=128,
        upsampling_kernel_size=4,
    )
    projection = modeling_canine.ConvProjection(config)

    batch_size = 2
    mol_seq_len = 8
    input_dim = config.hidden_size * 2
    inputs = torch.randn(batch_size, mol_seq_len, input_dim)

    output = projection(inputs)
    # Output should be back to hidden_size
    assert output.shape == (batch_size, mol_seq_len, config.hidden_size)


def test_canine_for_sequence_classification():
    """Test CanineForSequenceClassification."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
        num_labels=3,
    )
    model = modeling_canine.CanineForSequenceClassification(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.logits.shape == (batch_size, config.num_labels)


def test_canine_for_sequence_classification_with_labels():
    """Test CanineForSequenceClassification with labels."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
        num_labels=3,
    )
    model = modeling_canine.CanineForSequenceClassification(config)
    model.train()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))
    labels = torch.randint(0, config.num_labels, (batch_size,))

    outputs = model(input_ids, labels=labels)
    assert outputs.loss is not None
    assert outputs.logits.shape == (batch_size, config.num_labels)


def test_canine_for_token_classification():
    """Test CanineForTokenClassification."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
        num_labels=9,
    )
    model = modeling_canine.CanineForTokenClassification(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.logits.shape == (batch_size, seq_length, config.num_labels)


def test_canine_for_multiple_choice():
    """Test CanineForMultipleChoice."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
    )
    model = modeling_canine.CanineForMultipleChoice(config)
    model.eval()

    batch_size = 2
    num_choices = 4
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, num_choices, seq_length))
    attention_mask = torch.ones((batch_size, num_choices, seq_length))

    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask)

    assert outputs.logits.shape == (batch_size, num_choices)


def test_canine_for_question_answering():
    """Test CanineForQuestionAnswering."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        num_hash_functions=4,
        num_hash_buckets=1024,
        max_position_embeddings=512,
        local_transformer_stride=64,
        num_labels=2,  # start and end logits
    )
    model = modeling_canine.CanineForQuestionAnswering(config)
    model.eval()

    batch_size = 2
    seq_length = 32
    input_ids = torch.randint(0, 1000, (batch_size, seq_length))

    with torch.no_grad():
        outputs = model(input_ids)

    assert outputs.start_logits.shape == (batch_size, seq_length)
    assert outputs.end_logits.shape == (batch_size, seq_length)


def test_canine_attention():
    """Test CanineAttention layer."""
    config = CanineConfig(
        hidden_size=128,
        num_attention_heads=4,
        attention_probs_dropout_prob=0.0,
    )
    attention = modeling_canine.CanineAttention(config)

    batch_size = 2
    seq_length = 16
    hidden_states = torch.randn(batch_size, seq_length, config.hidden_size)

    output = attention(hidden_states)
    assert output[0].shape == (batch_size, seq_length, config.hidden_size)


def test_canine_encoder():
    """Test CanineEncoder."""
    config = CanineConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        attention_probs_dropout_prob=0.0,
    )
    encoder = modeling_canine.CanineEncoder(config)

    batch_size = 2
    seq_length = 16
    hidden_states = torch.randn(batch_size, seq_length, config.hidden_size)

    outputs = encoder(hidden_states)
    assert outputs.last_hidden_state.shape == (batch_size, seq_length, config.hidden_size)
