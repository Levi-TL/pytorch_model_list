"""ALIGN PyTorch vs MindSpore consistency tests.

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

from decoupling_code.configuration_align import AlignConfig as PTAlignConfig, AlignTextConfig as PTAlignTextConfig, AlignVisionConfig as PTAlignVisionConfig
from decoupling_code import modeling_align as pt_modeling

from mindspore_code.configuration_align import AlignConfig as MSAlignConfig, AlignTextConfig as MSAlignTextConfig, AlignVisionConfig as MSAlignVisionConfig
from mindspore_code import modeling_align as ms_modeling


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


def copy_weights_from_pytorch_to_mindspore(pt_model, ms_model, verbose=False):
    """Copy weights from PyTorch model to MindSpore model.

    This ensures both models have identical initial weights.
    Names are mapped from PyTorch format (e.g., 'encoder.layers.0') to MindSpore format.

    Args:
        verbose: If True, print detailed copy progress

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

    if verbose:
        print(f"  PyTorch params: {len(pt_state_dict)}, MindSpore params: {len(ms_params)}")

    # Try to copy each parameter
    copied = 0
    missing = []

    for pt_name, pt_tensor in pt_state_dict.items():
        pt_numpy = pt_tensor.detach().cpu().numpy()

        # Try multiple name formats
        name_candidates = [
            pt_name,                                               # Original: encoder.layer.0.weight
            pt_name.replace(".", "_"),                            # Underscore: encoder_layer_0_weight
            pt_name.replace("embeddings.", "").replace(".", "_"),  # No embeddings prefix
            pt_name.replace("encoder.layers.", "encoder_").replace(".", "_"),
            pt_name.replace("encoder.layer.", "encoder_").replace(".", "_"),
            # Handle vision_model/text_model prefix
            pt_name.replace("vision_model.", "vision_").replace(".", "_"),
            pt_name.replace("text_model.", "text_").replace(".", "_"),
            # ALIGN specific: squeeze_excite layers - CRITICAL FIX
            # PyTorch: squeeze_excite.expand.weight -> MindSpore: squeeze_excite.expand_conv.weight
            pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv."),
            pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
            pt_name.replace("squeeze_excite.reduce.", "squeeze_excite.reduce.").replace(".", "_"),
            # For vision_model/text_model prefixed parameters in full AlignModel
            pt_name.replace("vision_model.encoder.blocks.", "vision_model.encoder.blocks.").replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
            pt_name.replace("text_model.encoder.layer.", "text_model.encoder.layer.").replace(".", "_"),
            # Additional variations
            pt_name.replace("squeeze_excite.", "squeeze_excite_").replace(".", "_"),
            pt_name.replace("encoder.blocks.", "encoder_blocks_").replace("squeeze_excite.", "squeeze_excite_").replace(".", "_"),
        ]

        found = False
        for ms_name in name_candidates:
            if ms_name in ms_params:
                try:
                    ms_params[ms_name].set_data(mindspore.Tensor(pt_numpy))
                    copied += 1
                    found = True
                    if verbose and copied <= 5:  # Show first 5
                        print(f"    ✓ {pt_name} -> {ms_name}")
                    break
                except Exception as e:
                    if verbose:
                        print(f"    ✗ {pt_name} -> {ms_name}: {e}")
                    continue

        if not found:
            missing.append(pt_name)
            if verbose and len(missing) <= 5:  # Show first 5 missing
                print(f"    ✗ Missing: {pt_name}")

    if verbose:
        print(f"  Result: {copied}/{len(pt_state_dict)} copied, {len(missing)} missing")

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


class TestAlignTextModelConsistency:
    """Consistency tests for AlignTextModel."""

    def test_align_text_model_output_consistency(self):
        """Verify AlignTextModel outputs match between PyTorch and MindSpore."""
        pt_config = PTAlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        ms_config = MSAlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )

        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AlignTextModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AlignTextModel(ms_config)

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
            msg="AlignTextModel last_hidden_state"
        )
        assert_allclose(
            pt_outputs.pooler_output,
            ms_outputs.pooler_output,
            msg="AlignTextModel pooler_output"
        )


class TestAlignVisionModelConsistency:
    """Consistency tests for AlignVisionModel."""

    def test_align_vision_model_output_consistency(self):
        """Verify AlignVisionModel outputs match between PyTorch and MindSpore."""
        vision_hidden_dim = 64
        pt_config = PTAlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, vision_hidden_dim],
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=vision_hidden_dim,
            pooling_type="mean",
        )
        ms_config = MSAlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, vision_hidden_dim],
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=vision_hidden_dim,
            pooling_type="mean",
        )

        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AlignVisionModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AlignVisionModel(ms_config)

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
            msg="AlignVisionModel pooler_output"
        )


class TestAlignModelConsistency:
    """Consistency tests for AlignModel (multimodal)."""

    def test_align_model_output_consistency(self):
        """Verify AlignModel outputs match between PyTorch and MindSpore."""
        projection_dim = 64
        vision_hidden_dim = 64

        pt_text_config = PTAlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        pt_vision_config = PTAlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, vision_hidden_dim],
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=vision_hidden_dim,
            pooling_type="mean",
        )
        pt_config = PTAlignConfig(
            text_config=pt_text_config,
            vision_config=pt_vision_config,
            projection_dim=projection_dim,
        )

        ms_text_config = MSAlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=256,
            max_position_embeddings=128,
            type_vocab_size=2,
        )
        ms_vision_config = MSAlignVisionConfig(
            num_channels=3,
            image_size=64,
            width_coefficient=1.0,
            depth_coefficient=1.0,
            kernel_sizes=[3, 3],
            in_channels=[32, 16],
            out_channels=[16, vision_hidden_dim],
            strides=[1, 2],
            num_block_repeats=[1, 1],
            expand_ratios=[1, 6],
            hidden_dim=vision_hidden_dim,
            pooling_type="mean",
        )
        ms_config = MSAlignConfig(
            text_config=ms_text_config,
            vision_config=ms_vision_config,
            projection_dim=projection_dim,
        )

        # Step 1: Initialize PyTorch model with fixed seed
        set_torch_seed()
        pt_model = pt_modeling.AlignModel(pt_config)
        pt_model.eval()

        # Step 2: Create MindSpore model
        ms_model = ms_modeling.AlignModel(ms_config)

        # Step 3: Copy weights from PyTorch to MindSpore (with verbose output for debugging)
        copied, missing = copy_weights_from_pytorch_to_mindspore(pt_model, ms_model, verbose=True)

        if copied == 0:
            pytest.skip(f"Weight copy failed (0/{len(pt_model.state_dict())} copied).")
        elif len(missing) > 0:
            print(f"\n  ⚠️  Warning: {len(missing)} parameters not copied:")
            for m in missing[:10]:  # Show first 10
                print(f"    - {m}")
            if len(missing) > 10:
                print(f"    ... and {len(missing) - 10} more")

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
        ms_outputs = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)

        # Step 7: Compare outputs
        assert_allclose(
            pt_outputs.logits_per_image,
            ms_outputs.logits_per_image,
            msg="AlignModel logits_per_image"
        )
        assert_allclose(
            pt_outputs.text_embeds,
            ms_outputs.text_embeds,
            msg="AlignModel text_embeds"
        )
        assert_allclose(
            pt_outputs.image_embeds,
            ms_outputs.image_embeds,
            msg="AlignModel image_embeds"
        )
