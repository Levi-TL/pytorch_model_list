"""Test script for Qwen3OmniMoe standalone model."""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from models.qwen3_omni_moe_standalone import (
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeModel,
    Qwen3OmniMoeTextModel,
    Qwen3OmniMoeVisionModel,
    Qwen3OmniMoeAudioModel,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeVisionConfig,
    Qwen3OmniMoeAudioConfig,
)


def test_config():
    """Test configuration classes."""
    print("Testing configuration classes...")
    
    text_config = Qwen3OmniMoeTextConfig(
        vocab_size=3584,
        hidden_size=2048,
        intermediate_size=18944,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=1024,
    )
    
    vision_config = Qwen3OmniMoeVisionConfig(
        hidden_size=1152,
        depth=4,
        num_heads=12,
    )
    
    audio_config = Qwen3OmniMoeAudioConfig(
        d_model=640,
        encoder_layers=4,
        encoder_attention_heads=10,
    )
    
    config = Qwen3OmniMoeConfig(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
        audio_token_id=151646,
        image_token_id=151655,
        video_token_id=151656,
    )
    
    assert config.text_config.hidden_size == 2048
    assert config.vision_config.hidden_size == 1152
    assert config.audio_config.d_model == 640
    print("  Configuration classes test passed!")


def test_text_model():
    """Test text model."""
    print("Testing text model...")
    
    config = Qwen3OmniMoeTextConfig(
        vocab_size=3584,
        hidden_size=2048,
        intermediate_size=18944,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=1024,
    )
    
    model = Qwen3OmniMoeTextModel(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    input_ids = torch.randint(0, config.vocab_size, (1, 16)).to(device)
    attention_mask = torch.ones(1, 16).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    
    hidden_states = outputs[0]
    assert hidden_states.shape == (1, 16, config.hidden_size)
    print(f"  Text model output shape: {hidden_states.shape}")
    print("  Text model test passed!")


def test_vision_model():
    """Test vision model."""
    print("Testing vision model...")
    
    config = Qwen3OmniMoeVisionConfig(
        hidden_size=1152,
        depth=4,
        num_heads=12,
    )
    
    model = Qwen3OmniMoeVisionModel(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    pixel_values = torch.randn(1, 3, 224, 224).to(device)
    grid_thw = torch.tensor([[4, 14, 14]]).to(device)
    
    with torch.no_grad():
        outputs, _ = model(pixel_values, grid_thw)
    
    assert outputs.shape[0] == 1
    assert outputs.shape[2] == config.out_hidden_size
    print(f"  Vision model output shape: {outputs.shape}")
    print("  Vision model test passed!")


def test_audio_model():
    """Test audio model."""
    print("Testing audio model...")
    
    config = Qwen3OmniMoeAudioConfig(
        d_model=640,
        encoder_layers=4,
        encoder_attention_heads=10,
    )
    
    model = Qwen3OmniMoeAudioModel(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    audio_inputs = torch.randn(1, 100, 128).to(device)
    
    with torch.no_grad():
        outputs = model(audio_inputs)
    
    assert outputs.shape[0] == 1
    assert outputs.shape[1] == 100
    assert outputs.shape[2] == config.output_dim
    print(f"  Audio model output shape: {outputs.shape}")
    print("  Audio model test passed!")


def test_multimodal_model():
    """Test multimodal model."""
    print("Testing multimodal model...")
    
    text_config = Qwen3OmniMoeTextConfig(
        vocab_size=3584,
        hidden_size=2048,
        intermediate_size=18944,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=1024,
    )
    
    vision_config = Qwen3OmniMoeVisionConfig(
        hidden_size=1152,
        depth=4,
        num_heads=12,
    )
    
    audio_config = Qwen3OmniMoeAudioConfig(
        d_model=640,
        encoder_layers=4,
        encoder_attention_heads=10,
    )
    
    config = Qwen3OmniMoeConfig(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
    )
    
    model = Qwen3OmniMoeModel(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    input_ids = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    attention_mask = torch.ones(1, 16).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    
    hidden_states = outputs[0]
    assert hidden_states.shape == (1, 16, config.text_config.hidden_size)
    print(f"  Multimodal model output shape (text): {hidden_states.shape}")
    print("  Multimodal model test passed!")


def test_for_conditional_generation():
    """Test for conditional generation model."""
    print("Testing for conditional generation model...")
    
    text_config = Qwen3OmniMoeTextConfig(
        vocab_size=3584,
        hidden_size=2048,
        intermediate_size=18944,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=1024,
    )
    
    vision_config = Qwen3OmniMoeVisionConfig(
        hidden_size=1152,
        depth=4,
        num_heads=12,
    )
    
    audio_config = Qwen3OmniMoeAudioConfig(
        d_model=640,
        encoder_layers=4,
        encoder_attention_heads=10,
    )
    
    config = Qwen3OmniMoeConfig(
        text_config=text_config,
        vision_config=vision_config,
        audio_config=audio_config,
    )
    
    model = Qwen3OmniMoeForConditionalGeneration(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    input_ids = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    attention_mask = torch.ones(1, 16).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    
    assert outputs.logits.shape == (1, 16, config.text_config.vocab_size)
    print(f"  For conditional generation logits shape: {outputs.logits.shape}")
    print("  For conditional generation test passed!")


def test_loss_computation():
    """Test loss computation."""
    print("Testing loss computation...")
    
    text_config = Qwen3OmniMoeTextConfig(
        vocab_size=3584,
        hidden_size=2048,
        intermediate_size=18944,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=1024,
    )
    
    config = Qwen3OmniMoeConfig(
        text_config=text_config,
    )
    
    model = Qwen3OmniMoeForConditionalGeneration(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    input_ids = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    attention_mask = torch.ones(1, 16).to(device)
    labels = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
        )
    
    assert outputs.loss is not None
    print(f"  Loss value: {outputs.loss.item():.4f}")
    print("  Loss computation test passed!")


def test_moe_routing():
    """Test MoE routing."""
    print("Testing MoE routing...")
    
    text_config = Qwen3OmniMoeTextConfig(
        vocab_size=3584,
        hidden_size=2048,
        intermediate_size=18944,
        num_hidden_layers=4,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        decoder_sparse_step=1,
        max_position_embeddings=1024,
    )
    
    config = Qwen3OmniMoeConfig(
        text_config=text_config,
    )
    
    model = Qwen3OmniMoeForConditionalGeneration(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    input_ids = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    attention_mask = torch.ones(1, 16).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_router_logits=True,
        )
    
    assert outputs.aux_loss is not None
    print(f"  MoE auxiliary loss: {outputs.aux_loss.item():.4f}")
    print("  MoE routing test passed!")


def main():
    """Run all tests."""
    print("=" * 50)
    print("Qwen3OmniMoe Standalone Model Test Suite")
    print("=" * 50)
    print()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print()
    
    try:
        test_config()
        test_text_model()
        test_vision_model()
        test_audio_model()
        test_multimodal_model()
        test_for_conditional_generation()
        test_loss_computation()
        test_moe_routing()
        
        print()
        print("=" * 50)
        print("All tests passed successfully!")
        print("=" * 50)
        return 0
        
    except Exception as e:
        print()
        print("=" * 50)
        print(f"Test failed with error: {str(e)}")
        print("=" * 50)
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
