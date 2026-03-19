# AyaVision MindSpore modeling tests

import sys
import os
import numpy as np

import pytest

pytestmark = pytest.mark.mindspore

mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")
nn = pytest.importorskip("mindspore.nn")

# Helper function for creating tensors
def make_tensor(data, dtype=None):
    """Create a MindSpore tensor from numpy array or data"""
    if hasattr(data, 'numpy'):
        data = data.numpy()
    return mindspore.Tensor(data, dtype=dtype)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aya_vision import AyaVisionConfig
from mindspore_code import modeling_aya_vision


class TestAyaVisionMindSporeModelingImport:
    def test_import_modeling_classes(self):
        """Test that all modeling classes can be imported"""
        assert hasattr(modeling_aya_vision, "AyaVisionMultiModalProjector")
        assert hasattr(modeling_aya_vision, "AyaVisionPreTrainedModel")
        assert hasattr(modeling_aya_vision, "AyaVisionModel")
        assert hasattr(modeling_aya_vision, "AyaVisionForConditionalGeneration")
        assert hasattr(modeling_aya_vision, "AyaVisionCausalLMOutputWithPast")
        assert hasattr(modeling_aya_vision, "AyaVisionModelOutputWithPast")


class TestAyaVisionMultiModalProjectorMS:
    def test_projector_creation(self):
        """Test creating MultiModalProjector with small config"""
        # Create a minimal config for testing
        text_config = type('obj', (object,), {'hidden_size': 256, 'vocab_size': 1000})()
        vision_config = type('obj', (object,), {'hidden_size': 128})()

        config = AyaVisionConfig(
            text_config=text_config,
            vision_config=vision_config,
            downsample_factor=2,
            adapter_layer_norm_eps=1e-6,
        )
        projector = modeling_aya_vision.AyaVisionMultiModalProjector(config)
        assert projector is not None
        assert projector.downsample_factor == 2

    def test_projector_construct(self):
        """Test projector construct pass"""
        text_config = type('obj', (object,), {'hidden_size': 256, 'vocab_size': 1000})()
        vision_config = type('obj', (object,), {'hidden_size': 128})()

        config = AyaVisionConfig(
            text_config=text_config,
            vision_config=vision_config,
            downsample_factor=2,
            adapter_layer_norm_eps=1e-6,
        )
        projector = modeling_aya_vision.AyaVisionMultiModalProjector(config)

        # Create dummy input: batch=2, seq=16 (4x4 grid), features=128
        batch_size = 2
        seq_len = 16  # 4x4 image patches
        feature_dim = 128
        image_features = mindspore.Tensor(np.random.randn(batch_size, seq_len, feature_dim).astype(np.float32))

        output = projector.construct(image_features)

        # After pixel shuffle and projection, shape should change
        assert output is not None
        # Output should have shape (batch, new_seq_len, text_hidden_size)
        assert output.shape[0] == batch_size


class TestAyaVisionModelMS:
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

    def test_model_construct_text_only(self):
        """Test model construct with text only (no images)"""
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

        # Create dummy text input
        batch_size = 2
        seq_len = 10
        input_ids = mindspore.Tensor(np.random.randint(0, 1000, size=(batch_size, seq_len)).astype(np.int32))

        outputs = model.construct(input_ids=input_ids)

        assert outputs is not None
        assert hasattr(outputs, 'last_hidden_state')
        assert outputs.last_hidden_state is not None


class TestAyaVisionForConditionalGenerationMS:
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

    def test_model_construct_text_only(self):
        """Test conditional generation model construct"""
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

        batch_size = 2
        seq_len = 10
        input_ids = mindspore.Tensor(np.random.randint(0, 1000, size=(batch_size, seq_len)).astype(np.int32))

        outputs = model.construct(input_ids=input_ids)

        assert outputs is not None
        assert hasattr(outputs, 'logits')
        assert outputs.logits is not None
        # Logits should be (batch, seq, vocab_size)
        assert outputs.logits.shape[0] == batch_size
        assert outputs.logits.shape[2] == config.text_config.vocab_size
