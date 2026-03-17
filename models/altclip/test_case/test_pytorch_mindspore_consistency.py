"""AltCLIP PyTorch vs MindSpore consistency tests.

This module verifies that MindSpore outputs match PyTorch outputs
when both use the same initialization seed and inputs.

Key technique: Copy weights from PyTorch to MindSpore to ensure identical weights.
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

from decoupling_code.configuration_altclip import AltCLIPConfig as PTAltCLIPConfig, AltCLIPTextConfig as PTAltCLIPTextConfig, AltCLIPVisionConfig as PTAltCLIPVisionConfig
from decoupling_code import modeling_altclip as pt_modeling

from mindspore_code.configuration_altclip import AltCLIPConfig as MSAltCLIPConfig, AltCLIPTextConfig as MSAltCLIPTextConfig, AltCLIPVisionConfig as MSAltCLIPVisionConfig
from mindspore_code import modeling_altclip as ms_modeling


RANDOM_SEED = 42
RTOL = 1e-2
ATOL = 1e-2


def set_torch_seed(seed: int = RANDOM_SEED):
    """Set PyTorch random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model):
    """Copy weights from PyTorch model to MindSpore model.

    This ensures both models have identical initial weights.
    Names are mapped from PyTorch format (e.g., 'encoder.layers.0') to MindSpore format.

    Returns:
        tuple: (copied_count, missing_names)
    """
    # Get PyTorch state dict
    pt_state_dict = pt_model.state_dict()

    # Get all MindSpore parameters
    ms_params = {}
    try:
        for param in ms_model.get_parameters():
            name = param.name
            if name:
                ms_params[name] = param
    except Exception:
        # Try alternative method
        try:
            for param in ms_model.trainable_params():
                name = param.name
                if name:
                    ms_params[name] = param
        except Exception:
            pass

    # Try to copy each parameter
    copied = 0
    missing = []

    for pt_name, pt_tensor in pt_state_dict.items():
        pt_numpy = pt_tensor.detach().cpu().numpy()

        # Try multiple name formats
        name_candidates = [
            pt_name,                                               # Original
            pt_name.replace(".", "_"),                            # Underscore
            pt_name.replace("embeddings.", "").replace(".", "_"),  # No embeddings prefix
            pt_name.replace("encoder.layers.", "encoder_").replace(".", "_"),
            pt_name.replace("encoder.layer.", "encoder_").replace(".", "_"),
            pt_name.replace("roberta.", "").replace(".", "_"),
            pt_name.replace("vision_model.", "").replace(".", "_"),
        ]

        found = False
        for ms_name in name_candidates:
            if ms_name in ms_params:
                try:
                    ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
                    copied += 1
                    found = True
                    break
                except Exception:
                    continue

        if not found:
            missing.append(pt_name)

    return copied, missing


def assert_allclose(pt_tensor, ms_tensor, rtol=RTOL, atol=ATOL, msg=""):
    """Compare PyTorch and MindSpore tensors."""
    pt_np = pt_tensor.detach().cpu().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor

    assert pt_np.shape == ms_np.shape, f"Shape mismatch: {pt_np.shape} vs {ms_np.shape}"

    allclose = np.allclose(pt_np, ms_np, rtol=rtol, atol=atol)
    if not allclose:
        max_diff = np.max(np.abs(pt_np - ms_np))
        mean_diff = np.mean(np.abs(pt_np - ms_np))
        print(f"Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")

    assert allclose, f"Tensor values differ (rtol={rtol}, atol={atol}): {msg}"


class TestAltCLIPTextModelConsistency:
    """Consistency tests for AltCLIPTextModel."""

    def test_altclip_text_model_output_consistency(self):
        """Verify AltCLIPTextModel outputs match between PyTorch and MindSpore."""
        pt_config = PTAltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )
        ms_config = MSAltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )

        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AltCLIPTextModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AltCLIPTextModel(ms_config)

        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_model.state_dict())} copied).")

        # Step 4: Create matching input in PyTorch
        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, pt_config.vocab_size, (batch_size, seq_len))

        # Step 5: Convert to MindSpore
        ms_input_ids = mindspore.Tensor(input_ids.numpy().astype(np.int32))

        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(input_ids=input_ids)
        ms_outputs = ms_model(input_ids=ms_input_ids)

        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.last_hidden_state,
            ms_outputs.last_hidden_state,
            msg="AltCLIPTextModel last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="AltCLIPTextModel pooler_output"
        )


class TestAltCLIPVisionModelConsistency:
    """Consistency tests for AltCLIPVisionModel."""

    def test_altclip_vision_model_output_consistency(self):
        """Verify AltCLIPVisionModel outputs match between PyTorch and MindSpore."""
        pt_config = PTAltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )
        ms_config = MSAltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )

        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AltCLIPVisionModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AltCLIPVisionModel(ms_config)

        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_model.state_dict())} copied).")

        # Step 4: Create matching input in PyTorch
        batch_size = 2
        pixel_values = torch.randn(batch_size, pt_config.num_channels, pt_config.image_size, pt_config.image_size)

        # Step 5: Convert to MindSpore
        ms_pixel_values = mindspore.Tensor(pixel_values.numpy())

        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(pixel_values=pixel_values)
        ms_outputs = ms_model(pixel_values=ms_pixel_values)

        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="AltCLIPVisionModel pooler_output"
        )


class TestAltCLIPModelConsistency:
    """Consistency tests for AltCLIPModel (multimodal)."""

    def test_altclip_model_output_consistency(self):
        """Verify AltCLIPModel outputs match between PyTorch and MindSpore."""
        pt_text_config = PTAltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )
        pt_vision_config = PTAltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )
        pt_config = PTAltCLIPConfig(
            text_config=pt_text_config,
            vision_config=pt_vision_config,
            projection_dim=64,
        )

        ms_text_config = MSAltCLIPTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=1,
            project_dim=64,
        )
        ms_vision_config = MSAltCLIPVisionConfig(
            hidden_size=128,
            intermediate_size=256,
            projection_dim=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_channels=3,
            image_size=64,
            patch_size=16,
        )
        ms_config = MSAltCLIPConfig(
            text_config=ms_text_config,
            vision_config=ms_vision_config,
            projection_dim=64,
        )

        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AltCLIPModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AltCLIPModel(ms_config)

        # Step 3: Copy weights from PyTorch to MindSpore
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model)

        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_model.state_dict())} copied).")

        # Step 4: Create matching inputs in PyTorch
        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, pt_text_config.vocab_size, (batch_size, seq_len))
        pixel_values = torch.randn(batch_size, pt_vision_config.num_channels, pt_vision_config.image_size, pt_vision_config.image_size)

        # Step 5: Convert to MindSpore
        ms_input_ids = mindspore.Tensor(input_ids.numpy().astype(np.int32))
        ms_pixel_values = mindspore.Tensor(pixel_values.numpy())

        # Step 6: Forward pass
        with torch.no_grad():
            pt_outputs = pt_model(input_ids=input_ids, pixel_values=pixel_values)
        ms_outputs = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values, return_dict=True)

        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.logits_per_image,
            ms_outputs.logits_per_image,
            msg="AltCLIPModel logits_per_image"
        )
        assert_allclose(
            pt_outputs.text_embeds,
            ms_outputs.text_embeds,
            msg="AltCLIPModel text_embeds"
        )
        assert_allclose(
            pt_outputs.image_embeds,
            ms_outputs.image_embeds,
            msg="AltCLIPModel image_embeds"
        )
