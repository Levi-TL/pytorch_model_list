# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Example script for using the Qwen3VLMoe model independently."""

import torch
from modeling_qwen3_vl_moe import Qwen3VLMoeForConditionalGeneration, Qwen3VLMoeConfig

def main():
    """Main function to demonstrate the model usage."""
    print("Initializing Qwen3VLMoe model...")
    
    # Create a small configuration for demonstration purposes
    config = Qwen3VLMoeConfig(
        text_config={
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "max_position_embeddings": 4096,
            "decoder_sparse_step": 1,
            "moe_intermediate_size": 1408,
            "num_experts_per_tok": 2,
            "num_experts": 8,
        },
        vision_config={
            "hidden_size": 1152,
            "out_hidden_size": 2048,
        }
    )
    
    # Initialize the model
    model = Qwen3VLMoeForConditionalGeneration(config)
    
    # Move model to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model initialized on device: {device}")
    
    # Create dummy input data
    batch_size = 1
    seq_length = 10
    
    # Text input
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length), device=device)
    attention_mask = torch.ones((batch_size, seq_length), device=device)
    
    print("Running forward pass...")
    
    # Run forward pass
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_router_logits=True
        )
    
    print("Forward pass completed successfully!")
    print(f"Logits shape: {outputs.logits.shape}")
    
    if outputs.aux_loss is not None:
        print(f"Auxiliary loss: {outputs.aux_loss.item()}")
    
    print("\nExample completed!")

if __name__ == "__main__":
    main()
