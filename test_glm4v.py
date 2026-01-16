# Copyright 2025 The ZhipuAI Inc. team and HuggingFace Inc. team. All rights reserved.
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
"""Test script for verifying GLM4V model can run independently."""

import torch
import sys
import os

# Add the models directory to the path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))

from glm4v import (
    Glm4vConfig,
    Glm4vForConditionalGeneration,
    Glm4vImageProcessor,
    Glm4vProcessor
)

def test_glm4v_config():
    """Test if GLM4V config can be initialized correctly."""
    print("Testing GLM4V configuration...")
    
    # Test vision config
    vision_config = Glm4vConfig.VisionConfig(
        hidden_size=768,
        num_heads=8,
        depth=4,
        image_size=224,
        patch_size=16
    )
    
    # Test text config
    text_config = Glm4vConfig.TextConfig(
        vocab_size=10000,
        hidden_size=768,
        num_attention_heads=8,
        num_hidden_layers=4,
        intermediate_size=3072
    )
    
    # Test full config
    config = Glm4vConfig(
        text_config=text_config,
        vision_config=vision_config
    )
    
    print("✓ GLM4V configuration initialized successfully!")
    return config

def test_glm4v_model_init(config):
    """Test if GLM4V model can be initialized correctly."""
    print("\nTesting GLM4V model initialization...")
    
    # Initialize the model
    model = Glm4vForConditionalGeneration(config)
    
    # Move to device if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    
    print(f"✓ GLM4V model initialized successfully on device: {device}!")
    return model, device

def test_glm4v_forward_pass(model, device, config):
    """Test if GLM4V model forward pass works correctly."""
    print("\nTesting GLM4V forward pass...")
    
    # Create dummy input data
    batch_size = 1
    seq_length = 10
    
    # Text input
    input_ids = torch.randint(0, config.text_config.vocab_size, (batch_size, seq_length), device=device)
    attention_mask = torch.ones((batch_size, seq_length), device=device)
    
    # Image input (dummy)
    image = torch.randn(batch_size, 3, config.vision_config.image_size, config.vision_config.image_size, device=device)
    
    # Run forward pass
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            images=image
        )
    
    print(f"✓ Forward pass completed successfully!")
    print(f"  Logits shape: {outputs.logits.shape}")
    return outputs

def test_glm4v_processor():
    """Test if GLM4V processor works correctly."""
    print("\nTesting GLM4V processor...")
    
    # Initialize processor components
    image_processor = Glm4vImageProcessor()
    processor = Glm4vProcessor(image_processor=image_processor)
    
    print("✓ GLM4V processor initialized successfully!")
    return processor

def main():
    """Main test function for GLM4V model."""
    print("=" * 60)
    print("Testing GLM4V Model Independence")
    print("=" * 60)
    
    try:
        # Test configuration
        config = test_glm4v_config()
        
        # Test model initialization
        model, device = test_glm4v_model_init(config)
        
        # Test forward pass
        test_glm4v_forward_pass(model, device, config)
        
        # Test processor
        test_glm4v_processor()
        
        print("\n" + "=" * 60)
        print("✅ ALL TESTS PASSED! GLM4V model can run independently.")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ TEST FAILED with error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
