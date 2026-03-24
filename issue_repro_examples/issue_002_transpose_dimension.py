"""
MindSpore Bug Report: Tensor.transpose dimension mismatch

Issue: MindSpore 2.7.1 Tensor.transpose requires explicit dimension handling for attention
Model: bark
Location: modeling_bark.py:31 - k.transpose(-1, -2)

Error Message:
ValueError: For Tensor.transpose, the number of axes must be equal to the dimension of Tensor,
but got 2 in the number of axes.

Root Cause:
When q and k are reshaped for multi-head attention, their dimensions change.
PyTorch's k.transpose(-1, -2) works with dynamic negative indexing, but MindSpore
transpose requires explicit dimension indices that match the actual tensor dimensions.

Reproduction:
"""

import mindspore
from mindspore import mint
import numpy as np

# Simulate attention mechanism
def test_transpose_issue():
    batch_size, seq_len, hidden_size = 2, 10, 64
    num_heads, head_dim = 8, 8
    
    # Create k tensor like in attention (after reshape for multi-head)
    # Shape: (batch, seq_len, hidden) -> (batch, seq_len, num_heads, head_dim)
    k = mint.randn(batch_size, seq_len, hidden_size)
    
    # Reshape to multi-head format: (batch, seq_len, num_heads, head_dim)
    k = k.view(batch_size, seq_len, num_heads, head_dim)
    
    print(f"k.shape before transpose: {k.shape}")  # (2, 10, 8, 8)
    
    # ❌ PyTorch style - FAILS in MindSpore
    # When using negative indices after view, the transpose doesn't work as expected
    try:
        k_transposed = k.transpose(-1, -2)
        print(f"PyTorch style (-1, -2) worked: {k_transposed.shape}")
    except Exception as e:
        print(f"❌ PyTorch style (-1, -2) FAILED: {e}")
    
    # ✅ MindSpore correct way - explicit dimension indices
    # For shape (batch, seq_len, num_heads, head_dim), we want to swap last two dims
    # (0, 1, 2, 3) -> (0, 1, 3, 2) means swapping dims 2 and 3
    k_transposed_correct = k.transpose(0, 1, 3, 2)
    print(f"✅ MindSpore style (0, 1, 3, 2) worked: {k_transposed_correct.shape}")
    
    # Alternative: use permute if available
    # k_permuted = mint.permute(k, (0, 1, 3, 2))
    
    return k_transposed_correct

if __name__ == "__main__":
    print("=" * 60)
    print("Testing MindSpore Tensor.transpose dimension issue")
    print("=" * 60)
    result = test_transpose_issue()
    print(f"\nFinal result shape: {result.shape}")
    print("Expected: (batch, seq_len, head_dim, num_heads)")
    print("=" * 60)
    
    # Test in actual attention context
    print("\n--- Testing in attention context ---")
    hidden_states = mint.randn(2, 10, 64)  # (batch, seq, hidden)
    
    # Simulate att_proj and chunk
    q = mint.randn(2, 10, 64)
    k = mint.randn(2, 10, 64)
    v = mint.randn(2, 10, 64)
    
    # Reshape for multi-head: (batch, seq, heads, head_dim)
    q = q.view(2, 10, 8, 8).transpose(0, 2, 1, 3)  # (batch, heads, seq, head_dim)
    k = k.view(2, 10, 8, 8).transpose(0, 2, 1, 3)
    
    print(f"q shape after reshape+transpose: {q.shape}")
    print(f"k shape after reshape+transpose: {k.shape}")
    
    # Now transpose k for attention: (batch, heads, seq, head_dim) -> (batch, heads, head_dim, seq)
    k_t = k.transpose(0, 1, 3, 2)
    print(f"k_t shape for matmul: {k_t.shape}")
    
    # matmul
    attn_weights = mint.matmul(q, k_t)
    print(f"attn_weights shape: {attn_weights.shape}")
    print("✅ Attention computation successful!")
