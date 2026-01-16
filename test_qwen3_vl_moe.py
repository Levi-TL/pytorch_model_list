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
"""Test script for verifying Qwen3-VL-MOE model can run independently."""

import torch
import sys
import os

# Add the models directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from qwen3_vl_moe_standalone import (
    Qwen3VLMoeConfig,
    Qwen3VLMoeForConditionalGeneration,
    Qwen3VLMoeModel,
    Qwen3VLMoeVisionModel,
    Qwen3VLMoeTextModel
)

def test_qwen3_vl_moe_config():
    """Test if Qwen3-VL-MOE config can be initialized correctly."""
    print("Testing Qwen3-VL-MOE configuration...")
    
    # Test vision config
    vision_config = Qwen3VLMoeConfig.VisionConfig(
        hidden_size=576,
        out_hidden_size=1024
    )
    
    # Test text config
    text_config = Qwen3VLMoeConfig.TextConfig(
        vocab_size=10000,
        hidden_size=1024,
        num_attention_heads=8,
        num_key_value_heads=4,
        num_hidden_layers=4,
        intermediate_size=4096,
        decoder_sparse_step=1,
        moe_intermediate_size=2048,
        num_experts_per_tok=2,
        num_experts=4,
        max_position_embeddings=2048
    )
    
    # Test full config
    config = Qwen3VLMoeConfig(
        text_config=text_config,
        vision_config=vision_config
    )
    
    print("✓ Qwen3-VL-MOE configuration initialized successfully!")
    return config

def test_qwen3_vl_moe_model_init(config):
    """Test if Qwen3-VL-MOE model can be initialized correctly."""
    print("\nTesting Qwen3-VL-MOE model initialization...")
    
    # Initialize the model
    model = Qwen3VLMoeForConditionalGeneration(config)
    
    # Move to device if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    print(f"✓ Qwen3-VL-MOE model initialized successfully on device: {device}!")
    return model, device

def test_qwen3_vl_moe_forward_pass(model, device, config):
    """Test if Qwen3-VL-MOE model forward pass works correctly."""
    print("\nTesting Qwen3-VL-MOE forward pass...")
    
    # Create dummy input data
    batch_size = 1
    seq_length = 10
    
    # Text input
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length), device=device)
    attention_mask = torch.ones((batch_size, seq_length), device=device)
    
    # Run forward pass with router logits
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_router_logits=True
        )
    
    print(f"✓ Forward pass completed successfully!")
    print(f"  Logits shape: {outputs.logits.shape}")
    
    if outputs.aux_loss is not None:
        print(f"  Auxiliary loss: {outputs.aux_loss.item()}")
    
    return outputs

def test_qwen3_vl_moe_separate_modules(config):
    """Test if Qwen3-VL-MOE separate modules work correctly."""
    print("\nTesting Qwen3-VL-MOE separate modules...")
    
    # Test vision model
    vision_model = Qwen3VLMoeVisionModel(config.vision_config)
    print("  ✓ Vision model initialized successfully!")
    
    # Test text model
    text_model = Qwen3VLMoeTextModel(config.text_config)
    print("  ✓ Text model initialized successfully!")
    
    # Test full model without generation head
    full_model = Qwen3VLMoeModel(config)
    print("  ✓ Full model initialized successfully!")
    
    return vision_model, text_model, full_model

def test_qwen3_vl_moe_moe_features(model, device, config):
    """Test if MOE features work correctly."""
    print("\nTesting Qwen3-VL-MOE MOE features...")
    
    # Create dummy input data
    batch_size = 1
    seq_length = 5
    
    # Text input
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length), device=device)
    attention_mask = torch.ones((batch_size, seq_length), device=device)
    
    # Run forward pass with MOE features enabled
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_router_logits=True,
            return_dict=True
        )
    
    print("✓ MOE features tested successfully!")
    print(f"  Router logits available: {'router_logits' in outputs}")
    print(f"  Auxiliary loss available: {outputs.aux_loss is not None}")
    
    return outputs

def main():
    """Main test function for Qwen3-VL-MOE model."""
    print("=" * 60)
    print("Testing Qwen3-VL-MOE Model Independence")
    print("=" * 60)
    
    try:
        # Test configuration
        config = test_qwen3_vl_moe_config()
        
        # Test model initialization
        model, device = test_qwen3_vl_moe_model_init(config)
        
        # Test forward pass
        test_qwen3_vl_moe_forward_pass(model, device, config)
        
        # Test separate modules
        test_qwen3_vl_moe_separate_modules(config)
        
        # Test MOE features
        test_qwen3_vl_moe_moe_features(model, device, config)
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED! Qwen3-VL-MOE model can run independently.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
