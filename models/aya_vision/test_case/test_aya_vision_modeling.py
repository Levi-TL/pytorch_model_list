# AyaVision PyTorch modeling tests

import sys
import os

import pytest
import torch

pytestmark = pytest.mark.pytorch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_aya_vision import AyaVisionConfig
from decoupling_code import modeling_aya_vision


class TestAyaVisionModelingImport:
    def test_import_modeling_classes(self):
        """Test that all modeling classes can be imported"""
        assert hasattr(modeling_aya_vision, "AyaVisionMultiModalProjector")
        assert hasattr(modeling_aya_vision, "AyaVisionPreTrainedModel")
        assert hasattr(modeling_aya_vision, "AyaVisionModel")
        assert hasattr(modeling_aya_vision, "AyaVisionForConditionalGeneration")
        assert hasattr(modeling_aya_vision, "AyaVisionCausalLMOutputWithPast")
        assert hasattr(modeling_aya_vision, "AyaVisionModelOutputWithPast")


class TestAyaVisionMultiModalProjector:
    def test_projector_creation(self):
        """Test creating MultiModalProjector with small config"""
        # Create a minimal config for testing using dict
        config = AyaVisionConfig(
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
            },
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            downsample_factor=2,
            adapter_layer_norm_eps=1e-6,
        )
        projector = modeling_aya_vision.AyaVisionMultiModalProjector(config)
        assert projector is not None
        assert projector.downsample_factor == 2

    def test_projector_forward(self):
        """Test projector forward pass"""
        config = AyaVisionConfig(
            text_config={
                "hidden_size": 256,
                "vocab_size": 1000,
                "intermediate_size": 512,
                "num_hidden_layers": 2,
            },
            vision_config={
                "hidden_size": 128,
                "intermediate_size": 256,
                "patch_size": 14,
                "image_size": 224,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
            },
            downsample_factor=2,
            adapter_layer_norm_eps=1e-6,
        )

        projector = modeling_aya_vision.AyaVisionMultiModalProjector(config)

        # Create dummy input: batch=2, seq=16 (4x4 grid), features=128
        batch_size = 2
        seq_len = 16  # 4x4 image patches
        feature_dim = 128
        image_features = torch.randn(batch_size, seq_len, feature_dim)

        with torch.no_grad():
            output = projector(image_features)

        # After pixel shuffle and projection, output is a 4D tensor
        # Shape: (batch, height//df, width//df, text_hidden_size)
        # For input (2, 16, 128) with downsample_factor=2: output is (2, 2, 2, 256)
        assert output is not None
        assert output.shape[0] == batch_size
        # The output should have the correct hidden size in the last dimension
        assert output.shape[-1] == config.text_config.hidden_size


class TestAyaVisionModel:
    def test_model_creation(self):
        """Test creating AyaVisionModel with small config"""
        config = AyaVisionConfig(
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
        )
        model = modeling_aya_vision.AyaVisionModel(config)
        assert model is not None
        assert hasattr(model, 'vision_tower')
        assert hasattr(model, 'multi_modal_projector')
        assert hasattr(model, 'language_model')

    def test_model_forward_text_only(self):
        """Test model forward with text only (no images)"""
        config = AyaVisionConfig(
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
        model = modeling_aya_vision.AyaVisionModel(config)
        model.eval()

        # Create dummy text input
        batch_size = 2
        seq_len = 10
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs is not None
        assert hasattr(outputs, 'last_hidden_state')
        assert outputs.last_hidden_state is not None


class TestAyaVisionForConditionalGeneration:
    def test_model_creation(self):
        """Test creating AyaVisionForConditionalGeneration"""
        config = AyaVisionConfig(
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
        )
        model = modeling_aya_vision.AyaVisionForConditionalGeneration(config)
        assert model is not None
        assert hasattr(model, 'model')
        assert hasattr(model, 'lm_head')

    def test_model_forward_text_only(self):
        """Test conditional generation model forward"""
        config = AyaVisionConfig(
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
        model = modeling_aya_vision.AyaVisionForConditionalGeneration(config)
        model.eval()

        batch_size = 2
        seq_len = 10
        input_ids = torch.randint(0, 1000, (batch_size, seq_len))

        with torch.no_grad():
            outputs = model(input_ids=input_ids)

        assert outputs is not None
        assert hasattr(outputs, 'logits')
        assert outputs.logits is not None
        # Logits should be (batch, seq, vocab_size)
        assert outputs.logits.shape[0] == batch_size
        assert outputs.logits.shape[2] == config.text_config.vocab_size
