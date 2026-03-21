"""
Test for AyaVision MindSpore model.
"""

import sys
import os
import pytest

pytestmark = pytest.mark.mindspore

import mindspore
from mindspore import Tensor

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mindspore_code.configuration_aya_vision import AyaVisionConfig, SiglipVisionConfig, Cohere2Config
from mindspore_code.modeling_aya_vision import (
    AyaVisionForConditionalGeneration,
    AyaVisionModel,
    AyaVisionMultiModalProjector,
)


@pytest.mark.mindspore
class TestAyaVisionConfig:
    """Test AyaVision configuration."""

    def test_default_config_creation(self):
        """Test creating config with default values."""
        config = AyaVisionConfig()
        
        assert config.image_token_index == 999
        assert config.downsample_factor == 2
        assert config.adapter_layer_norm_eps == 1e-6
        assert config.tie_word_embeddings == True
        assert config.vision_feature_select_strategy == "full"
        assert config.vision_feature_layer == -1
        
    def test_custom_config_values(self):
        """Test creating config with custom values."""
        config = AyaVisionConfig(
            image_token_index=1000,
            downsample_factor=4,
            vision_feature_select_strategy="default",
            vision_feature_layer=-2,
        )
        
        assert config.image_token_index == 1000
        assert config.downsample_factor == 4
        assert config.vision_feature_select_strategy == "default"
        assert config.vision_feature_layer == -2

    def test_vision_config(self):
        """Test vision config structure."""
        config = AyaVisionConfig()
        
        assert config.vision_config.hidden_size == 1024
        assert config.vision_config.intermediate_size == 4096
        assert config.vision_config.patch_size == 14
        assert config.vision_config.image_size == 336
        assert config.vision_config.num_hidden_layers == 4
        assert config.vision_config.num_attention_heads == 16

    def test_text_config(self):
        """Test text config structure."""
        config = AyaVisionConfig()
        
        assert config.text_config.vocab_size == 1000
        assert config.text_config.hidden_size == 1024
        assert config.text_config.num_hidden_layers == 4
        assert config.text_config.num_attention_heads == 16

    def test_invalid_vision_feature_strategy(self):
        """Test invalid vision feature strategy raises error."""
        with pytest.raises(ValueError):
            AyaVisionConfig(vision_feature_select_strategy="invalid")

    def test_config_dict_creation(self):
        """Test creating config from dict."""
        vision_dict = {
            "hidden_size": 768,
            "intermediate_size": 2048,
            "num_hidden_layers": 12,
        }
        text_dict = {
            "vocab_size": 500,
            "hidden_size": 768,
        }
        
        config = AyaVisionConfig(
            vision_config=vision_dict,
            text_config=text_dict,
        )
        
        assert config.vision_config.hidden_size == 768
        assert config.text_config.vocab_size == 500


@pytest.mark.mindspore
class TestAyaVisionMultiModalProjector:
    """Test multimodal projector."""

    def test_projector_creation(self):
        """Test creating multimodal projector."""
        config = AyaVisionConfig()
        projector = AyaVisionMultiModalProjector(config)
        
        assert projector.downsample_factor == 2
        assert projector.alignment_intermediate_size == config.text_config.hidden_size

    def test_projector_forward(self):
        """Test projector forward pass."""
        config = AyaVisionConfig()
        projector = AyaVisionMultiModalProjector(config)
        
        # Create dummy input: batch_size=2, seq_len=576 (for 336x336 image with 14x14 patches)
        batch_size = 2
        seq_len = 576  # (336/14)^2 = 24^2 = 576
        hidden_size = config.vision_config.hidden_size
        
        image_features = Tensor(mindspore.numpy.randn(batch_size, seq_len, hidden_size), mindspore.float32)
        
        output = projector(image_features)
        
        # After pixel shuffle with downsample_factor=2:
        # seq_len becomes 576/4 = 144
        expected_seq_len = seq_len // (config.downsample_factor ** 2)
        assert output.shape[0] == batch_size
        assert output.shape[1] == expected_seq_len
        assert output.shape[2] == config.text_config.hidden_size

    def test_pixel_shuffle(self):
        """Test pixel shuffle operation."""
        config = AyaVisionConfig()
        projector = AyaVisionMultiModalProjector(config)
        
        batch_size = 2
        seq_len = 576  # (336/14)^2 = 24^2 = 576
        hidden_size = config.vision_config.hidden_size
        
        image_features = Tensor(mindspore.numpy.randn(batch_size, seq_len, hidden_size), mindspore.float32)
        shuffled = projector.pixel_shuffle(image_features)
        
        # After pixel shuffle with downsample_factor=2
        expected_seq_len = seq_len // (config.downsample_factor ** 2)
        assert shuffled.shape == (batch_size, expected_seq_len, hidden_size * (config.downsample_factor ** 2))


@pytest.mark.mindspore
class TestAyaVisionModel:
    """Test AyaVision model."""

    def test_model_creation(self):
        """Test creating AyaVision model."""
        config = AyaVisionConfig()
        model = AyaVisionModel(config)
        
        assert model.vision_tower is not None
        assert model.multi_modal_projector is not None
        assert model.language_model is not None

    def test_get_image_features(self):
        """Test get_image_features method."""
        config = AyaVisionConfig()
        model = AyaVisionModel(config)
        
        # Create dummy pixel values
        batch_size = 2
        num_channels = 3
        image_size = 336
        pixel_values = Tensor(mindspore.numpy.randn(batch_size, num_channels, image_size, image_size), mindspore.float32)
        
        outputs = model.get_image_features(pixel_values)
        
        assert outputs.pooler_output is not None
        assert outputs.last_hidden_state is not None

    def test_model_forward_with_pixel_values(self):
        """Test model forward with pixel values."""
        config = AyaVisionConfig()
        model = AyaVisionModel(config)
        
        batch_size = 2
        num_image_tokens = 144  # 576 / 4 = 144
        text_tokens = 10
        seq_len = num_image_tokens + text_tokens
        
        # Create dummy inputs
        pixel_values = Tensor(mindspore.numpy.randn(batch_size, 3, 336, 336), mindspore.float32)
        input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
        # Add image tokens
        input_ids[:, :num_image_tokens] = config.image_token_id
        
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
        )
        
        assert outputs.last_hidden_state is not None
        assert outputs.image_hidden_states is not None

    def test_model_forward_without_pixel_values(self):
        """Test model forward without pixel values (text only)."""
        config = AyaVisionConfig()
        model = AyaVisionModel(config)
        
        batch_size = 2
        seq_len = 10
        
        input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
        
        outputs = model(input_ids=input_ids)
        
        assert outputs.last_hidden_state is not None
        assert outputs.image_hidden_states is None

    def test_model_forward_with_inputs_embeds(self):
        """Test model forward with inputs_embeds."""
        config = AyaVisionConfig()
        model = AyaVisionModel(config)
        
        batch_size = 2
        seq_len = 10
        hidden_size = config.text_config.hidden_size
        
        inputs_embeds = Tensor(mindspore.numpy.randn(batch_size, seq_len, hidden_size), mindspore.float32)
        
        outputs = model(inputs_embeds=inputs_embeds)
        
        assert outputs.last_hidden_state is not None


@pytest.mark.mindspore
class TestAyaVisionForConditionalGeneration:
    """Test AyaVision for conditional generation."""

    def test_model_creation(self):
        """Test creating conditional generation model."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        assert model.model is not None
        assert model.lm_head is not None

    def test_forward_with_labels(self):
        """Test forward pass with labels for loss computation."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        batch_size = 2
        num_image_tokens = 144
        text_tokens = 10
        seq_len = num_image_tokens + text_tokens
        
        pixel_values = Tensor(mindspore.numpy.randn(batch_size, 3, 336, 336), mindspore.float32)
        input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
        # Add image tokens
        input_ids[:, :num_image_tokens] = config.image_token_id
        labels = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
        
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            labels=labels,
        )
        
        assert outputs.logits is not None
        assert outputs.logits.shape == (batch_size, seq_len, config.text_config.vocab_size)

    def test_forward_without_labels(self):
        """Test forward pass without labels."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        batch_size = 2
        num_image_tokens = 144
        text_tokens = 10
        seq_len = num_image_tokens + text_tokens
        
        pixel_values = Tensor(mindspore.numpy.randn(batch_size, 3, 336, 336), mindspore.float32)
        input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
        # Add image tokens
        input_ids[:, :num_image_tokens] = config.image_token_id
        
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
        )
        
        assert outputs.logits is not None
        assert outputs.loss is None

    def test_get_input_embeddings(self):
        """Test get_input_embeddings method."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        embeddings = model.get_input_embeddings()
        assert embeddings is not None

    def test_get_output_embeddings(self):
        """Test get_output_embeddings method."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        embeddings = model.get_output_embeddings()
        assert embeddings is not None

    def test_prepare_inputs_for_generation(self):
        """Test prepare_inputs_for_generation."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (2, 10)), mindspore.int32)
        pixel_values = Tensor(mindspore.numpy.randn(2, 3, 336, 336), mindspore.float32)
        
        # First iteration should include pixel_values
        model_inputs = model.prepare_inputs_for_generation(
            input_ids,
            pixel_values=pixel_values,
            is_first_iteration=True,
        )
        assert "pixel_values" in model_inputs
        assert model_inputs["pixel_values"] is not None
        
        # Subsequent iterations should not include pixel_values
        model_inputs = model.prepare_inputs_for_generation(
            input_ids,
            pixel_values=pixel_values,
            is_first_iteration=False,
        )
        assert model_inputs.get("pixel_values") is None


@pytest.mark.mindspore
class TestAyaVisionIntegration:
    """Integration tests for AyaVision."""

    def test_end_to_end_generation(self):
        """Test end-to-end forward pass."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        batch_size = 1
        num_image_tokens = 144
        text_tokens = 20
        seq_len = num_image_tokens + text_tokens
        
        # Create inputs
        pixel_values = Tensor(mindspore.numpy.randn(batch_size, 3, 336, 336), mindspore.float32)
        input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
        # Add image tokens
        input_ids[:, :num_image_tokens] = config.image_token_id
        attention_mask = Tensor(mindspore.numpy.ones((batch_size, seq_len)), mindspore.int32)
        
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )
        
        # Verify outputs
        assert outputs.logits is not None
        assert outputs.logits.shape == (batch_size, seq_len, config.text_config.vocab_size)
        assert outputs.image_hidden_states is not None

    def test_different_batch_sizes(self):
        """Test with different batch sizes."""
        config = AyaVisionConfig()
        model = AyaVisionForConditionalGeneration(config)
        
        num_image_tokens = 144
        text_tokens = 10
        
        for batch_size in [1, 2, 4]:
            seq_len = num_image_tokens + text_tokens
            pixel_values = Tensor(mindspore.numpy.randn(batch_size, 3, 336, 336), mindspore.float32)
            input_ids = Tensor(mindspore.ops.randint(0, config.text_config.vocab_size, (batch_size, seq_len)), mindspore.int32)
            # Add image tokens
            input_ids[:, :num_image_tokens] = config.image_token_id
            
            outputs = model(
                input_ids=input_ids,
                pixel_values=pixel_values,
            )
            
            assert outputs.logits.shape[0] == batch_size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
