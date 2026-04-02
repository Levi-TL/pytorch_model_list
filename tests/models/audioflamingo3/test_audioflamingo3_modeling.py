# AudioFlamingo3 PyTorch tests - includes config and modeling tests

import sys
import os
import pytest

# Mark all tests in this file as pytorch tests
pytestmark = pytest.mark.pytorch

import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_audioflamingo3 import (
    AudioFlamingo3Config,
    AudioFlamingo3EncoderConfig,
)
from decoupling_code.modeling_audioflamingo3 import (
    AudioFlamingo3Encoder,
    AudioFlamingo3MultiModalProjector,
    AudioFlamingo3Attention,
    AudioFlamingo3EncoderLayer,
)


# ==================== Config Tests ====================

def test_audioflamingo3_encoder_config_default():
    """Test default AudioFlamingo3EncoderConfig values."""
    config = AudioFlamingo3EncoderConfig()

    assert config.num_mel_bins == 128
    assert config.hidden_size == 1280
    assert config.num_hidden_layers == 32
    assert config.num_attention_heads == 20
    assert config.intermediate_size == 5120
    assert config.dropout == 0.0
    assert config.attention_dropout == 0.0
    assert config.activation_dropout == 0.0
    assert config.activation_function == "gelu"
    assert config.initializer_range == 0.02
    assert config.layerdrop == 0.0
    assert config.scale_embedding is False
    assert config.max_source_positions == 1500


def test_audioflamingo3_encoder_config_custom():
    """Test custom AudioFlamingo3EncoderConfig values."""
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        dropout=0.1,
        activation_function="relu",
    )

    assert config.num_mel_bins == 80
    assert config.hidden_size == 768
    assert config.num_hidden_layers == 12
    assert config.num_attention_heads == 12
    assert config.intermediate_size == 3072
    assert config.dropout == 0.1
    assert config.activation_function == "relu"


def test_audioflamingo3_config_default():
    """Test default AudioFlamingo3Config values."""
    config = AudioFlamingo3Config()

    assert config.audio_token_id == 151669
    assert config.projector_hidden_act == "gelu"
    assert config.projector_bias is True
    assert isinstance(config.audio_config, AudioFlamingo3EncoderConfig)


def test_audioflamingo3_config_save_load(tmp_path):
    """Test config save and load functionality."""
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=256,
        num_hidden_layers=4,
        num_attention_heads=8,
    )

    # Save
    save_dir = tmp_path / "test_config"
    config.save_pretrained(save_dir)

    # Check file exists
    assert (save_dir / "config.json").exists()

    # Load
    loaded_config = AudioFlamingo3EncoderConfig.from_pretrained(save_dir)
    assert loaded_config.num_mel_bins == 80
    assert loaded_config.hidden_size == 256
    assert loaded_config.num_hidden_layers == 4
    assert loaded_config.num_attention_heads == 8


# ==================== Modeling Tests ====================

def test_import_modeling_audioflamingo3():
    """Test that all expected classes can be imported."""
    from decoupling_code import modeling_audioflamingo3

    assert hasattr(modeling_audioflamingo3, "AudioFlamingo3Encoder")
    assert hasattr(modeling_audioflamingo3, "AudioFlamingo3PreTrainedModel")
    assert hasattr(modeling_audioflamingo3, "AudioFlamingo3MultiModalProjector")
    assert hasattr(modeling_audioflamingo3, "AudioFlamingo3Attention")
    assert hasattr(modeling_audioflamingo3, "AudioFlamingo3EncoderLayer")


def test_audioflamingo3_encoder_forward():
    """Test AudioFlamingo3Encoder forward pass."""
    # Small config for testing
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        dropout=0.0,
        max_source_positions=128,
    )

    model = AudioFlamingo3Encoder(config)
    model.eval()

    # Create dummy input: (batch, num_mel_bins, seq_len)
    batch_size = 2
    seq_len = 100
    input_features = torch.randn(batch_size, config.num_mel_bins, seq_len)

    # Create mask: (batch, seq_len) - 1 for valid, 0 for padding
    input_features_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
    # Mask out some positions in second sample
    input_features_mask[1, 80:] = 0

    with torch.no_grad():
        outputs = model(input_features, input_features_mask=input_features_mask)

    # Check output structure
    assert hasattr(outputs, "last_hidden_state")
    assert outputs.pooler_output is None

    # Calculate expected sequence length after conv downsampling
    # conv2 has stride=2, so seq_len -> (seq_len - 1) // 2 + 1
    expected_seq_len = (seq_len - 1) // 2 + 1
    # Then avg_pool1d with stride=2 -> (expected_seq_len - 1) // 2 + 1 (if using ceil mode)
    # But our avg_pooler uses default floor mode: expected_seq_len // 2
    expected_final_seq_len = expected_seq_len // 2

    assert outputs.last_hidden_state.shape == (batch_size, expected_final_seq_len, config.hidden_size)


def test_audioflamingo3_encoder_without_mask():
    """Test AudioFlamingo3Encoder without mask."""
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_source_positions=64,
    )

    model = AudioFlamingo3Encoder(config)
    model.eval()

    batch_size = 1
    seq_len = 50
    input_features = torch.randn(batch_size, config.num_mel_bins, seq_len)

    with torch.no_grad():
        outputs = model(input_features)

    expected_seq_len = (seq_len - 1) // 2 + 1
    expected_final_seq_len = expected_seq_len // 2

    assert outputs.last_hidden_state.shape == (batch_size, expected_final_seq_len, config.hidden_size)


def test_audioflamingo3_attention_forward():
    """Test AudioFlamingo3Attention forward pass."""
    embed_dim = 128
    num_heads = 4

    attention = AudioFlamingo3Attention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.0,
    )
    attention.eval()

    batch_size = 2
    seq_len = 16
    hidden_states = torch.randn(batch_size, seq_len, embed_dim)

    # Create attention mask: (batch, 1, seq_len, seq_len)
    attention_mask = torch.zeros(batch_size, 1, seq_len, seq_len)

    with torch.no_grad():
        output, attn_weights = attention(hidden_states, attention_mask=attention_mask)

    assert output.shape == (batch_size, seq_len, embed_dim)
    assert attn_weights is not None


def test_audioflamingo3_encoder_layer_forward():
    """Test AudioFlamingo3EncoderLayer forward pass."""
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        dropout=0.0,
    )

    layer = AudioFlamingo3EncoderLayer(config)
    layer.eval()

    batch_size = 2
    seq_len = 16
    hidden_states = torch.randn(batch_size, seq_len, config.hidden_size)

    # Create attention mask: (batch, 1, seq_len, seq_len)
    attention_mask = torch.zeros(batch_size, 1, seq_len, seq_len)

    with torch.no_grad():
        output, _ = layer(hidden_states, attention_mask)

    assert output.shape == (batch_size, seq_len, config.hidden_size)


def test_audioflamingo3_projector():
    """Test AudioFlamingo3MultiModalProjector forward pass."""
    config = AudioFlamingo3Config(
        audio_config=AudioFlamingo3EncoderConfig(hidden_size=128),
        text_config={"hidden_size": 256},
        projector_bias=True,
    )

    projector = AudioFlamingo3MultiModalProjector(config)
    projector.eval()

    batch_size = 2
    seq_len = 10
    audio_features = torch.randn(batch_size, seq_len, 128)

    with torch.no_grad():
        output = projector(audio_features)

    assert output.shape == (batch_size, seq_len, 256)


def test_audioflamingo3_encoder_get_set_input_embeddings():
    """Test get_input_embeddings and set_input_embeddings."""
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
    )

    model = AudioFlamingo3Encoder(config)

    # Get input embeddings (conv1)
    embeddings = model.get_input_embeddings()
    assert embeddings is model.conv1

    # Set new input embeddings
    new_conv = torch.nn.Conv1d(config.num_mel_bins, config.hidden_size, kernel_size=3, padding=1)
    model.set_input_embeddings(new_conv)
    assert model.conv1 is new_conv
    assert model.get_input_embeddings() is new_conv


def test_audioflamingo3_encoder_gradient_checkpointing():
    """Test that gradient checkpointing flag exists."""
    config = AudioFlamingo3EncoderConfig(
        num_mel_bins=80,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
    )

    model = AudioFlamingo3Encoder(config)
    assert hasattr(model, 'gradient_checkpointing')
    assert model.gradient_checkpointing is False


def test_audioflamingo3_attention_invalid_config():
    """Test that attention raises error for invalid embed_dim/num_heads combination."""
    with pytest.raises(ValueError, match="embed_dim must be divisible by num_heads"):
        AudioFlamingo3Attention(
            embed_dim=100,  # Not divisible by 3
            num_heads=3,
        )
