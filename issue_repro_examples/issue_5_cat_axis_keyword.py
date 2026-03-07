"""
问题 5：mint.cat 不接受 axis 关键字参数
场景：PyTorch torch.cat(tensors, dim=1)；映射为 mint.cat(tensors, axis=1) 时失败
PyTorch：运行成功
MindSpore：TypeError: cat() got an unexpected keyword argument 'axis'
"""

def run_pytorch():
    import torch
    a = torch.randn(2, 3, 4)
    b = torch.randn(2, 5, 4)
    out = torch.cat([a, b], dim=1)
    print("PyTorch OK: shape =", out.shape)

def run_mindspore():
    import mindspore.mint as mint
    a = mint.randn(2, 3, 4)
    b = mint.randn(2, 5, 4)
    out = mint.cat([a, b], axis=1)
    print("MindSpore OK: shape =", out.shape)

if __name__ == "__main__":
    print("=== PyTorch (dim=1) ===")
    run_pytorch()
    print("\n=== MindSpore (axis=1 关键字) ===")
    try:
        run_mindspore()
    except Exception as e:
        print("MindSpore FAILED:", type(e).__name__, str(e)[:120])
