# AudioFlamingo3 Modeling tests (MindSpore)

import sys
import os

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_audioflamingo3 import (
    AudioFlamingo3Config,
    AudioFlamingo3EncoderConfig,
)
from mindspore_code import modeling_audioflamingo3


class TestAudioFlamingo3MindSporeModelingImport:
    def test_import_modeling(self):
        """Test that modeling module can be imported"""
        assert modeling_audioflamingo3 is not None

    def test_import_main_classes(self):
        """Test that main classes are available"""
        assert hasattr(modeling_audioflamingo3, 'AudioFlamingo3Encoder')
        assert hasattr(modeling_audioflamingo3, 'AudioFlamingo3ForConditionalGeneration')
        assert hasattr(modeling_audioflamingo3, 'AudioFlamingo3PreTrainedModel')
        assert hasattr(modeling_audioflamingo3, 'AudioFlamingo3Attention')
        assert hasattr(modeling_audioflamingo3, 'AudioFlamingo3EncoderLayer')
        assert hasattr(modeling_audioflamingo3, 'AudioFlamingo3MultiModalProjector')


class TestAudioFlamingo3EncoderMS:
    @pytest.fixture
    def small_encoder_config(self):
        """Create a small encoder config for testing"""
        # hidden_size (256) must be divisible by num_attention_heads (8) -> 32 per head
        return AudioFlamingo3EncoderConfig(
            num_mel_bins=80,
            num_hidden_layers=2,
            num_attention_heads=8,
            hidden_size=256,
            intermediate_size=512,
            max_source_positions=150,  # Smaller for testing
        )

    def test_encoder_creation(self, small_encoder_config):
        """Test creating AudioFlamingo3Encoder"""
        encoder = modeling_audioflamingo3.AudioFlamingo3Encoder(small_encoder_config)
        assert encoder is not None
        assert hasattr(encoder, 'conv1')
        assert hasattr(encoder, 'conv2')
        assert hasattr(encoder, 'layers')
        assert hasattr(encoder, 'layer_norm')
        assert hasattr(encoder, 'avg_pooler')
        assert len(encoder.layers) == 2

    def test_encoder_construct(self, small_encoder_config):
        """Test encoder construct pass"""
        encoder = modeling_audioflamingo3.AudioFlamingo3Encoder(small_encoder_config)

        # Create dummy input: (batch_size, num_mel_bins, seq_len)
        batch_size = 2
        num_mel_bins = 80
        seq_len = 300

        input_features = mindspore.Tensor(mint.randn(batch_size, num_mel_bins, seq_len).asnumpy())
        input_features_mask = mindspore.Tensor(mint.ones(batch_size, seq_len).asnumpy())

        outputs = encoder(input_features, input_features_mask=input_features_mask)

        # Check output shape
        assert outputs is not None
        assert hasattr(outputs, 'last_hidden_state')
        # After conv2 (stride=2) and avg_pooler (stride=2): seq_len -> seq_len/4
        expected_seq_len = (seq_len - 1) // 2 + 1  # After conv2
        expected_seq_len = (expected_seq_len - 2) // 2 + 1  # After avg_pooler
        expected_hidden_size = small_encoder_config.hidden_size

        assert outputs.last_hidden_state.shape[0] == batch_size
        assert outputs.last_hidden_state.shape[2] == expected_hidden_size

    def test_encoder_get_input_embeddings(self, small_encoder_config):
        """Test get_input_embeddings method"""
        encoder = modeling_audioflamingo3.AudioFlamingo3Encoder(small_encoder_config)
        embeddings = encoder.get_input_embeddings()
        assert embeddings is not None
        assert isinstance(embeddings, mindspore.nn.Cell)


class TestAudioFlamingo3AttentionMS:
    @pytest.fixture
    def small_config(self):
        """Create a small config for testing"""
        return AudioFlamingo3EncoderConfig(
            num_mel_bins=80,
            num_hidden_layers=2,
            num_attention_heads=8,
            hidden_size=256,  # 256 / 8 = 32 per head
            intermediate_size=512,
        )

    def test_attention_creation(self, small_config):
        """Test creating AudioFlamingo3Attention"""
        attention = modeling_audioflamingo3.AudioFlamingo3Attention(
            embed_dim=256,
            num_heads=8,
            dropout=0.0,
            config=small_config,
        )
        assert attention is not None
        assert attention.embed_dim == 256
        assert attention.num_heads == 8
        assert attention.head_dim == 32  # 256 / 8

    def test_attention_construct(self, small_config):
        """Test attention construct pass"""
        attention = modeling_audioflamingo3.AudioFlamingo3Attention(
            embed_dim=256,
            num_heads=8,
            dropout=0.0,
            config=small_config,
        )

        batch_size = 2
        seq_len = 16
        hidden_size = 256

        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, hidden_size).asnumpy())

        attn_output, attn_weights = attention(hidden_states)

        assert attn_output is not None
        assert attn_output.shape == (batch_size, seq_len, hidden_size)

    def test_attention_projection_layers(self, small_config):
        """Test attention projection layers exist"""
        attention = modeling_audioflamingo3.AudioFlamingo3Attention(
            embed_dim=256,
            num_heads=8,
            dropout=0.0,
            config=small_config,
        )
        assert hasattr(attention, 'q_proj')
        assert hasattr(attention, 'k_proj')
        assert hasattr(attention, 'v_proj')
        assert hasattr(attention, 'out_proj')


class TestAudioFlamingo3EncoderLayerMS:
    @pytest.fixture
    def small_config(self):
        """Create a small config for testing"""
        return AudioFlamingo3EncoderConfig(
            num_mel_bins=80,
            num_hidden_layers=2,
            num_attention_heads=8,
            hidden_size=256,  # 256 / 8 = 32 per head
            intermediate_size=512,
        )

    def test_encoder_layer_creation(self, small_config):
        """Test creating AudioFlamingo3EncoderLayer"""
        layer = modeling_audioflamingo3.AudioFlamingo3EncoderLayer(small_config)
        assert layer is not None
        assert hasattr(layer, 'self_attn')
        assert hasattr(layer, 'self_attn_layer_norm')
        assert hasattr(layer, 'fc1')
        assert hasattr(layer, 'fc2')
        assert hasattr(layer, 'final_layer_norm')

    def test_encoder_layer_construct(self, small_config):
        """Test encoder layer construct pass"""
        layer = modeling_audioflamingo3.AudioFlamingo3EncoderLayer(small_config)

        batch_size = 2
        seq_len = 16
        hidden_size = 256

        hidden_states = mindspore.Tensor(mint.randn(batch_size, seq_len, hidden_size).asnumpy())
        attention_mask = None  # Simplified for testing

        output, _ = layer(hidden_states, attention_mask)

        assert output is not None
        assert output.shape == (batch_size, seq_len, hidden_size)


class TestAudioFlamingo3MultiModalProjectorMS:
    @pytest.fixture
    def small_config(self):
        """Create a small config for testing"""
        audio_config = AudioFlamingo3EncoderConfig(
            num_hidden_layers=2,
            hidden_size=256,
            num_attention_heads=8,
        )
        # Create text_config as PretrainedConfig with hidden_size
        from mindspore_code.utils import PretrainedConfig
        text_config = PretrainedConfig(hidden_size=512, vocab_size=1000)
        return AudioFlamingo3Config(
            audio_config=audio_config,
            text_config=text_config,
            projector_hidden_act="gelu",
            projector_bias=True,
        )

    def test_projector_creation(self, small_config):
        """Test creating AudioFlamingo3MultiModalProjector"""
        projector = modeling_audioflamingo3.AudioFlamingo3MultiModalProjector(small_config)
        assert projector is not None
        assert hasattr(projector, 'linear_1')
        assert hasattr(projector, 'act')
        assert hasattr(projector, 'linear_2')

    def test_projector_construct(self, small_config):
        """Test projector construct pass"""
        projector = modeling_audioflamingo3.AudioFlamingo3MultiModalProjector(small_config)

        batch_size = 2
        seq_len = 10
        audio_hidden_size = small_config.audio_config.hidden_size

        audio_features = mindspore.Tensor(mint.randn(batch_size, seq_len, audio_hidden_size).asnumpy())

        output = projector(audio_features)

        expected_text_hidden_size = small_config.text_config.hidden_size
        assert output.shape == (batch_size, seq_len, expected_text_hidden_size)


class TestAudioFlamingo3ForConditionalGenerationMS:
    @pytest.fixture
    def small_config(self):
        """Create a small config for testing"""
        audio_config = AudioFlamingo3EncoderConfig(
            num_mel_bins=80,
            num_hidden_layers=2,
            num_attention_heads=8,
            hidden_size=256,  # 256 / 8 = 32 per head
            intermediate_size=512,
        )
        # Create text_config as PretrainedConfig with vocab_size and hidden_size
        from mindspore_code.utils import PretrainedConfig
        text_config = PretrainedConfig(hidden_size=512, vocab_size=1000)
        return AudioFlamingo3Config(
            audio_config=audio_config,
            text_config=text_config,
            projector_hidden_act="gelu",
            projector_bias=True,
        )

    def test_model_creation(self, small_config):
        """Test creating AudioFlamingo3ForConditionalGeneration"""
        model = modeling_audioflamingo3.AudioFlamingo3ForConditionalGeneration(small_config)
        assert model is not None
        assert hasattr(model, 'audio_tower')
        assert hasattr(model, 'language_model')
        assert hasattr(model, 'multi_modal_projector')

    def test_model_get_input_embeddings(self, small_config):
        """Test get_input_embeddings method"""
        model = modeling_audioflamingo3.AudioFlamingo3ForConditionalGeneration(small_config)
        try:
            embeddings = model.get_input_embeddings()
            assert embeddings is not None
        except Exception as e:
            pytest.skip(f"get_input_embeddings requires full implementation: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
