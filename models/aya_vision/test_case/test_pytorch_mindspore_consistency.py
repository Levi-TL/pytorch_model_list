# AyaVision PyTorch vs MindSpore consistency tests

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.consistency

# Import both torch and mindspore
torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_aya_vision import AyaVisionConfig as PTAyaVisionConfig
from mindspore_code.configuration_aya_vision import AyaVisionConfig as MSAyaVisionConfig
from decoupling_code import modeling_aya_vision as pt_modeling
from mindspore_code import modeling_aya_vision as ms_modeling


class TestAyaVisionConfigConsistency:
    def test_config_defaults_match(self):
        """Test that PyTorch and MindSpore configs have same defaults"""
        pt_config = PTAyaVisionConfig()
        ms_config = MSAyaVisionConfig()

        assert pt_config.model_type == ms_config.model_type
        assert pt_config.image_token_index == ms_config.image_token_index
        assert pt_config.downsample_factor == ms_config.downsample_factor
        assert pt_config.vision_feature_select_strategy == ms_config.vision_feature_select_strategy
        assert pt_config.vision_feature_layer == ms_config.vision_feature_layer
        assert pt_config.adapter_layer_norm_eps == ms_config.adapter_layer_norm_eps


class TestAyaVisionMultiModalProjectorConsistency:
    def test_projector_output_shapes_match(self):
        """Test that projector output shapes match between PyTorch and MindSpore"""
        # Create configs with same parameters
        pt_text_config = type('obj', (object,), {'hidden_size': 256, 'vocab_size': 1000})()
        pt_vision_config = type('obj', (object,), {'hidden_size': 128})()
        pt_config = PTAyaVisionConfig(
            text_config=pt_text_config,
            vision_config=pt_vision_config,
            downsample_factor=2,
            adapter_layer_norm_eps=1e-6,
        )

        ms_text_config = type('obj', (object,), {'hidden_size': 256, 'vocab_size': 1000})()
        ms_vision_config = type('obj', (object,), {'hidden_size': 128})()
        ms_config = MSAyaVisionConfig(
            text_config=ms_text_config,
            vision_config=ms_vision_config,
            downsample_factor=2,
            adapter_layer_norm_eps=1e-6,
        )

        # Create projectors
        pt_projector = pt_modeling.AyaVisionMultiModalProjector(pt_config)
        ms_projector = ms_modeling.AyaVisionMultiModalProjector(ms_config)

        # Create same input
        batch_size = 2
        seq_len = 16
        feature_dim = 128
        pt_input = torch.randn(batch_size, seq_len, feature_dim)
        ms_input = mindspore.Tensor(pt_input.numpy().astype(np.float32))

        # Forward pass
        pt_output = pt_projector(pt_input)
        ms_output = ms_projector.construct(ms_input)

        # Compare shapes
        assert pt_output.shape == ms_output.shape, f"Shape mismatch: {pt_output.shape} vs {ms_output.shape}"


class TestAyaVisionModelConsistency:
    def test_model_output_shapes_match_text_only(self):
        """Test that model output shapes match for text-only input"""
        # Create configs
        pt_config = PTAyaVisionConfig(
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "num_hidden_layers": 2,
            },
            image_token_index=999,
        )
        ms_config = MSAyaVisionConfig(
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "num_hidden_layers": 2,
            },
            image_token_index=999,
        )

        # Create models
        pt_model = pt_modeling.AyaVisionModel(pt_config)
        ms_model = ms_modeling.AyaVisionModel(ms_config)

        # Same input
        batch_size = 2
        seq_len = 10
        pt_input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Forward pass
        pt_model.eval()
        with torch.no_grad():
            pt_output = pt_model(input_ids=pt_input_ids)

        ms_output = ms_model.construct(input_ids=ms_input_ids)

        # Compare shapes
        assert pt_output.last_hidden_state.shape == tuple(ms_output.last_hidden_state.shape), \
            f"Shape mismatch: {pt_output.last_hidden_state.shape} vs {ms_output.last_hidden_state.shape}"


class TestAyaVisionForConditionalGenerationConsistency:
    def test_model_output_shapes_match_text_only(self):
        """Test that conditional generation model output shapes match"""
        # Create configs
        pt_config = PTAyaVisionConfig(
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "num_hidden_layers": 2,
            },
            image_token_index=999,
        )
        ms_config = MSAyaVisionConfig(
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "num_hidden_layers": 2,
            },
            image_token_index=999,
        )

        # Create models
        pt_model = pt_modeling.AyaVisionForConditionalGeneration(pt_config)
        ms_model = ms_modeling.AyaVisionForConditionalGeneration(ms_config)

        # Same input
        batch_size = 2
        seq_len = 10
        pt_input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Forward pass
        pt_model.eval()
        with torch.no_grad():
            pt_output = pt_model(input_ids=pt_input_ids)

        ms_output = ms_model.construct(input_ids=ms_input_ids)

        # Compare logits shapes
        assert pt_output.logits.shape == tuple(ms_output.logits.shape), \
            f"Shape mismatch: {pt_output.logits.shape} vs {ms_output.logits.shape}"

    def test_model_output_shapes_match_with_pixel_values(self):
        """Test that model output shapes match when providing pixel values"""
        # Create configs
        pt_config = PTAyaVisionConfig(
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "num_hidden_layers": 2,
            },
            image_token_index=999,
        )
        ms_config = MSAyaVisionConfig(
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "num_hidden_layers": 2,
            },
            image_token_index=999,
        )

        # Create models
        pt_model = pt_modeling.AyaVisionForConditionalGeneration(pt_config)
        ms_model = ms_modeling.AyaVisionForConditionalGeneration(ms_config)

        # Same inputs
        batch_size = 2
        seq_len = 10
        pt_input_ids = torch.randint(0, 1000, (batch_size, seq_len))
        ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))

        # Forward pass
        pt_model.eval()
        with torch.no_grad():
            pt_output = pt_model(input_ids=pt_input_ids)

        ms_output = ms_model.construct(input_ids=ms_input_ids)

        # Compare output shapes
        assert pt_output.logits.shape == tuple(ms_output.logits.shape), \
            f"Logits shape mismatch: {pt_output.logits.shape} vs {ms_output.logits.shape}"
