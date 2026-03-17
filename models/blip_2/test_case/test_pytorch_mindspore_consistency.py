"""BLIP-2 PyTorch vs MindSpore consistency tests.

This module verifies that MindSpore outputs match PyTorch outputs
when both use the same initialization seed and inputs.
"""

import sys
import os

import pytest
import numpy as np

pytestmark = pytest.mark.consistency

torch = pytest.importorskip("torch")
mindspore = pytest.importorskip("mindspore")
mint = pytest.importorskip("mindspore.mint")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_blip_2 import (
    Blip2Config as PTBlip2Config,
    Blip2VisionConfig as PTBlip2VisionConfig,
    Blip2QFormerConfig as PTBlip2QFormerConfig,
)
from decoupling_code import modeling_blip_2 as pt_modeling

from mindspore_code.configuration_blip_2 import (
    Blip2Config as MSBlip2Config,
    Blip2VisionConfig as MSBlip2VisionConfig,
    Blip2QFormerConfig as MSBlip2QFormerConfig,
)
from mindspore_code import modeling_blip_2 as ms_modeling


RANDOM_SEED = 42
# Tolerance for numerical comparison
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def set_mindspore_seed(seed: int = RANDOM_SEED):
    """Set MindSpore random seeds for reproducibility."""
    mindspore.set_seed(seed)


def assert_allclose(pt_tensor, ms_tensor, rtol=RTOL, atol=ATOL, msg=""):
    """Compare PyTorch and MindSpore tensors."""
    pt_np = pt_tensor.detach().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    assert pt_np.shape == ms_np.shape, f"Shape mismatch: {pt_np.shape} vs {ms_np.shape}"
    
    allclose = np.allclose(pt_np, ms_np, rtol=rtol, atol=atol)
    if not allclose:
        max_diff = np.max(np.abs(pt_np - ms_np))
        mean_diff = np.mean(np.abs(pt_np - ms_np))
        print(f"Max diff: {max_diff}, Mean diff: {mean_diff}")
    
    assert allclose, f"Tensor values differ (rtol={rtol}, atol={atol}): {msg}"


class TestBlip2VisionModelConsistency:
    """Consistency tests for Blip2VisionModel."""

    def test_vision_model_output_consistency(self):
        """Verify VisionModel outputs match between PyTorch and MindSpore.
        
        Both models use the same initialization seed and input tensor.
        """
        # Create configs
        pt_vision_config = PTBlip2VisionConfig(
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            image_size=112,
            patch_size=14,
        )
        ms_vision_config = MSBlip2VisionConfig(
            hidden_size=128,
            intermediate_size=512,
            num_hidden_layers=4,
            num_attention_heads=8,
            image_size=112,
            patch_size=14,
        )
        
        # Set seeds and initialize models
        set_torch_seed()
        pt_model = pt_modeling.Blip2VisionModel(pt_vision_config)
        pt_model.eval()
        
        set_mindspore_seed()
        ms_model = ms_modeling.Blip2VisionModel(ms_vision_config)
        
        # Create matching inputs (PyTorch -> MindSpore)
        pt_input = torch.randn(2, 3, 112, 112)
        ms_input = mindspore.Tensor(pt_input.numpy())
        
        # Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(pixel_values=pt_input)
        ms_outputs = ms_model(pixel_values=ms_input)
        
        # Compare outputs
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="pooler_output"
        )

    def test_vision_embeddings_output_consistency(self):
        """Test consistency of vision embeddings specifically."""
        pt_vision_config = PTBlip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        ms_vision_config = MSBlip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        
        set_torch_seed()
        pt_embeddings = pt_modeling.Blip2VisionEmbeddings(pt_vision_config)
        
        set_mindspore_seed()
        ms_embeddings = ms_modeling.Blip2VisionEmbeddings(ms_vision_config)
        
        # Test embeddings
        pt_input = torch.randn(1, 3, 56, 56)
        ms_input = mindspore.Tensor(pt_input.numpy())
        
        with torch.no_grad():
            pt_embedded = pt_embeddings(pt_input)
        ms_embedded = ms_embeddings(ms_input)
        
        assert_allclose(pt_embedded, ms_embedded, msg="vision embeddings")


class TestBlip2QFormerModelConsistency:
    """Consistency tests for Blip2QFormerModel."""

    def test_qformer_model_output_consistency(self):
        """Verify Q-Former outputs match between PyTorch and MindSpore."""
        pt_qformer_config = PTBlip2QFormerConfig(
            vocab_size=30522,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            encoder_hidden_size=128,
            cross_attention_frequency=2,
        )
        ms_qformer_config = MSBlip2QFormerConfig(
            vocab_size=30522,
            hidden_size=128,
            num_hidden_layers=4,
            num_attention_heads=8,
            intermediate_size=512,
            encoder_hidden_size=128,
            cross_attention_frequency=2,
        )
        
        set_torch_seed()
        pt_model = pt_modeling.Blip2QFormerModel(pt_qformer_config)
        pt_model.eval()
        
        set_mindspore_seed()
        ms_model = ms_modeling.Blip2QFormerModel(ms_qformer_config)
        
        # Create matching inputs
        batch_size, seq_len, hidden_size = 2, 65, 128
        num_query_tokens = 32
        
        pt_encoder_hidden = torch.randn(batch_size, seq_len, hidden_size)
        pt_query_tokens = torch.randn(batch_size, num_query_tokens, hidden_size)
        
        ms_encoder_hidden = mindspore.Tensor(pt_encoder_hidden.numpy())
        ms_query_tokens = mindspore.Tensor(pt_query_tokens.numpy())
        
        # Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(
                query_embeds=pt_query_tokens,
                encoder_hidden_states=pt_encoder_hidden,
            )
        ms_outputs = ms_model(
            query_embeds=ms_query_tokens,
            encoder_hidden_states=ms_encoder_hidden,
        )
        
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="Q-Former last_hidden_state"
        )


class TestBlip2VisionEmbeddingsConsistency:
    """Consistency tests for Blip2VisionEmbeddings."""

    def test_vision_embeddings_output_consistency(self):
        """Verify VisionEmbeddings outputs match between PyTorch and MindSpore."""
        pt_vision_config = PTBlip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        ms_vision_config = MSBlip2VisionConfig(
            hidden_size=64,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            image_size=56,
            patch_size=14,
        )
        
        # Initialize with same seed
        set_torch_seed()
        pt_embeddings = pt_modeling.Blip2VisionEmbeddings(pt_vision_config)
        pt_embeddings.eval()
        
        set_mindspore_seed()
        ms_embeddings = ms_modeling.Blip2VisionEmbeddings(ms_vision_config)
        
        # Create matching input
        pt_pixel_values = torch.randn(2, 3, 56, 56)
        ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())
        
        # Forward pass
        with torch.no_grad():
            pt_output = pt_embeddings(pt_pixel_values)
        ms_output = ms_embeddings(ms_pixel_values)
        
        # Compare outputs
        assert_allclose(pt_output, ms_output, msg="VisionEmbeddings output")


class TestBlip2QFormerLayerConsistency:
    """Consistency tests for Q-Former layer component."""

    def test_qformer_layer_output_consistency(self):
        """Verify Q-Former layer outputs match between PyTorch and MindSpore."""
        pt_qformer_config = PTBlip2QFormerConfig(
            vocab_size=30522,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            encoder_hidden_size=64,
            cross_attention_frequency=2,
        )
        ms_qformer_config = MSBlip2QFormerConfig(
            vocab_size=30522,
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            encoder_hidden_size=64,
            cross_attention_frequency=2,
        )
        
        # Initialize with same seed
        set_torch_seed()
        pt_layer = pt_modeling.Blip2QFormerLayer(pt_qformer_config, layer_idx=0)
        pt_layer.eval()
        
        set_mindspore_seed()
        ms_layer = ms_modeling.Blip2QFormerLayer(ms_qformer_config, layer_idx=0)
        
        # Create matching inputs
        batch_size, seq_len, hidden_size = 2, 32, 64
        pt_hidden_states = torch.randn(batch_size, seq_len, hidden_size)
        ms_hidden_states = mindspore.Tensor(pt_hidden_states.numpy())
        
        # Forward pass (self-attention only)
        with torch.no_grad():
            pt_output = pt_layer(pt_hidden_states)
        ms_output = ms_layer(ms_hidden_states)
        
        # Compare outputs
        assert_allclose(pt_output, ms_output, msg="Q-Former layer output")
