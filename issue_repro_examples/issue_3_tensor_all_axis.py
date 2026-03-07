"""
问题 3：tensor.all(dim=-1) / tensor.all(axis=-1)
场景：PyTorch tensor.all(dim=-1) 仅对最后一维归约，得到 (batch, seq)；MindSpore 可能忽略 axis 或返回标量
PyTorch：运行成功
MindSpore：可能返回标量，导致后续 .reshape 等失败
"""

def run_pytorch():
    import torch
    x = torch.randn(2, 8, 256) > 0.5
    out = x.all(dim=-1)
    print("PyTorch OK: shape =", out.shape, "dtype =", out.dtype)

def run_mindspore():
    import mindspore.mint as mint
    x = mint.randn(2, 8, 256) > 0.5
    try:
        out = x.all(axis=-1)
    except TypeError:
        out = x.all()
    print("MindSpore result: type =", type(out), "shape =" if hasattr(out, "shape") else " scalar =", getattr(out, "shape", out))
    out.reshape(out.shape + (1,))  # 若 out 为标量 bool 则失败

if __name__ == "__main__":
    print("=== PyTorch ===")
    run_pytorch()
    print("\n=== MindSpore ===")
    try:
        run_mindspore()
    except Exception as e:
        print("MindSpore FAILED:", type(e).__name__, str(e)[:120])
