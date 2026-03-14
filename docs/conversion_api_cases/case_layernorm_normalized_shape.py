# 接口：nn.LayerNorm(dim, eps=...) / LayerNorm(embed_dim, eps=...) → mint.nn.LayerNorm([dim], eps=...)
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    from torch import nn
    dim, eps = 64, 1e-6
    ln = nn.LayerNorm(dim, eps=eps)
    x = torch.randn(2, 10, dim)
    y = ln(x)
    assert y.shape == x.shape
    print("  [PyTorch]   nn.LayerNorm(dim, eps=...) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore LayerNorm 要求 normalized_shape 为可迭代，传标量会失败。"""
    from mindspore import nn, mint
    dim, eps = 64, 1e-6
    try:
        ln = nn.LayerNorm(dim, eps=eps)   # 或 mint.nn.LayerNorm(dim, eps=eps)
        x = mint.randn(2, 10, dim)
        y = ln(x)
        print("  [MindSpore] 1:1 LayerNorm(dim) unexpected success")
    except (TypeError, ValueError) as e:
        print("  [MindSpore] 1:1 LayerNorm(dim) 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：normalized_shape 改为 list，如 [dim]。"""
    from mindspore import mint
    dim, eps = 64, 1e-6
    ln = mint.nn.LayerNorm([dim], eps=eps)
    x = mint.randn(2, 10, dim)
    y = ln(x)
    assert y.shape == x.shape
    print("  [MindSpore] 等价 mint.nn.LayerNorm([dim], eps=...) OK")


if __name__ == "__main__":
    print("case_layernorm_normalized_shape")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
