"""Qwen3OmniMoe standalone model usage example."""

import torch
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

from models.qwen3_omni_moe_standalone import (
    Qwen3OmniMoeConfig,
    Qwen3OmniMoeForConditionalGeneration,
    Qwen3OmniMoeTextConfig,
    Qwen3OmniMoeVisionConfig,
    Qwen3OmniMoeAudioConfig,
)


def main():
    """Example usage of Qwen3OmniMoe standalone model."""
    print("Initializing Qwen3OmniMoe standalone model...")
    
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
    
    model = Qwen3OmniMoeForConditionalGeneration(config)
    model.eval()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"Model loaded on device: {device}")
    
    print("\n--- Text-only inference ---")
    input_ids = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    attention_mask = torch.ones(1, 16).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
    
    print(f"Text output logits shape: {outputs.logits.shape}")
    print(f"Text output logits sample: {outputs.logits[0, 0, :5]}")
    
    if outputs.aux_loss is not None:
        print(f"MoE auxiliary loss: {outputs.aux_loss.item():.4f}")
    
    print("\n--- Text with vision input ---")
    pixel_values = torch.randn(1, 3, 224, 224).to(device)
    image_grid_thw = torch.tensor([[4, 14, 14]]).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
        )
    
    print(f"Multimodal output logits shape: {outputs.logits.shape}")
    print(f"Multimodal output logits sample: {outputs.logits[0, 0, :5]}")
    
    print("\n--- Text with audio input ---")
    audio_values = torch.randn(1, 100, 128).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            audio_values=audio_values,
            attention_mask=attention_mask,
        )
    
    print(f"Multimodal (audio) output logits shape: {outputs.logits.shape}")
    print(f"Multimodal (audio) output logits sample: {outputs.logits[0, 0, :5]}")
    
    print("\n--- Computing loss ---")
    labels = torch.randint(0, config.text_config.vocab_size, (1, 16)).to(device)
    
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            output_router_logits=True,
        )
    
    print(f"Loss: {outputs.loss.item():.4f}")
    if outputs.aux_loss is not None:
        print(f"MoE auxiliary loss: {outputs.aux_loss.item():.4f}")
    
    print("\n--- Model architecture ---")
    print(f"Model total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Model trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    print("\n--- Test completed successfully ---")


if __name__ == "__main__":
    main()
