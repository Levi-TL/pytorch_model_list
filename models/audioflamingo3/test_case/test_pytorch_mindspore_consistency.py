# AudioFlamingo3 PyTorch vs MindSpore Consistency Tests

import sys
import os

import pytest

pytestmark = pytest.mark.consistency

import numpy as np

# PyTorch imports
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from decoupling_code.configuration_audioflamingo3 import (
    AudioFlamingo3Config as PTConfig,
    AudioFlamingo3EncoderConfig as PTEncoderConfig,
)
from decoupling_code.modeling_audioflamingo3 import (
    AudioFlamingo3Encoder as PTEncoder,
    AudioFlamingo3MultiModalProjector as PTProjector,
)

# MindSpore imports
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")
from mindspore_code.configuration_audioflamingo3 import (
    AudioFlamingo3Config as MSConfig,
    AudioFlamingo3EncoderConfig as MSEncoderConfig,
)
from mindspore_code.modeling_audioflamingo3 import (
    AudioFlamingo3Encoder as MSEncoder,
    AudioFlamingo3MultiModalProjector as MSProjector,
)


class TestConfigConsistency:
    """Test configuration consistency between PyTorch and MindSpore"""

    def test_encoder_config_values_match(self):
        """Test that encoder config values are the same"""
        pt_config = PTEncoderConfig()
        ms_config = MSEncoderConfig()

        assert pt_config.hidden_size == ms_config.hidden_size
        assert pt_config.num_hidden_layers == ms_config.num_hidden_layers
        assert pt_config.num_attention_heads == ms_config.num_attention_heads
        assert pt_config.intermediate_size == ms_config.intermediate_size
        assert pt_config.num_mel_bins == ms_config.num_mel_bins

    def test_main_config_values_match(self):
        """Test that main config values are the same"""
        pt_config = PTConfig()
        ms_config = MSConfig()

        assert pt_config.audio_token_id == ms_config.audio_token_id
        assert pt_config.projector_hidden_act == ms_config.projector_hidden_act
        assert pt_config.projector_bias == ms_config.projector_bias


class TestEncoderConsistency:
    """Test encoder consistency between PyTorch and MindSpore"""

    @pytest.fixture
    def encoder_config(self):
        """Create a small encoder config for testing"""
        return {
            "num_mel_bins": 80,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "hidden_size": 256,
            "intermediate_size": 512,
            "max_source_positions": 1500,
        }

    def test_encoder_output_shape_consistency(self, encoder_config):
        """Test that encoder output shapes match"""
        # Create models
        pt_encoder = PTEncoder(PTEncoderConfig(**encoder_config))
        ms_encoder = MSEncoder(MSEncoderConfig(**encoder_config))

        pt_encoder.eval()

        # Create input
        batch_size = 2
        num_mel_bins = 80
        seq_len = 300

        # PyTorch input
        pt_input = torch.randn(batch_size, num_mel_bins, seq_len)
        pt_mask = torch.ones(batch_size, seq_len)

        # MindSpore input (same values)
        ms_input = mindspore.Tensor(pt_input.numpy().astype(np.float32))
        ms_mask = mindspore.Tensor(pt_mask.numpy().astype(np.float32))

        # Forward pass
        with torch.no_grad():
            pt_output = pt_encoder(pt_input, input_features_mask=pt_mask)
        ms_output = ms_encoder(ms_input, input_features_mask=ms_mask)

        # Compare shapes
        assert pt_output.last_hidden_state.shape == tuple(ms_output.last_hidden_state.shape)

    def test_encoder_forward_runs(self, encoder_config):
        """Test that both encoders can run forward"""
        pt_encoder = PTEncoder(PTEncoderConfig(**encoder_config))
        ms_encoder = MSEncoder(MSEncoderConfig(**encoder_config))

        pt_encoder.eval()

        batch_size = 2
        num_mel_bins = 80
        seq_len = 300

        pt_input = torch.randn(batch_size, num_mel_bins, seq_len)
        pt_mask = torch.ones(batch_size, seq_len)

        ms_input = mindspore.Tensor(np.random.randn(batch_size, num_mel_bins, seq_len).astype(np.float32))
        ms_mask = mindspore.Tensor(np.ones((batch_size, seq_len), dtype=np.float32))

        # Both should run without error
        with torch.no_grad():
            pt_output = pt_encoder(pt_input, input_features_mask=pt_mask)
        ms_output = ms_encoder(ms_input, input_features_mask=ms_mask)

        assert pt_output is not None
        assert ms_output is not None


class TestProjectorConsistency:
    """Test projector consistency between PyTorch and MindSpore"""

    @pytest.fixture
    def projector_config(self):
        """Create a config for projector testing"""
        return {
            "audio_config": {"hidden_size": 256, "num_hidden_layers": 2},
            "text_config": {"hidden_size": 512, "vocab_size": 1000},
            "projector_hidden_act": "gelu",
            "projector_bias": True,
        }

    def test_projector_output_shape_consistency(self, projector_config):
        """Test that projector output shapes match"""
        pt_config = PTConfig(**projector_config)
        ms_config = MSConfig(**projector_config)

        pt_projector = PTProjector(pt_config)
        ms_projector = MSProjector(ms_config)

        pt_projector.eval()

        batch_size = 2
        seq_len = 10
        audio_hidden_size = 256

        pt_input = torch.randn(batch_size, seq_len, audio_hidden_size)
        ms_input = mindspore.Tensor(pt_input.numpy().astype(np.float32))

        with torch.no_grad():
            pt_output = pt_projector(pt_input)
        ms_output = ms_projector(ms_input)

        assert pt_output.shape == tuple(ms_output.shape)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
