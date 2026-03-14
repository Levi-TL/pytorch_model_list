# 接口：x.view(...) → x.reshape(...)
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    x = torch.randn(2, 3, 4)
    y = x.view(2, -1)         # (2, 12)
    assert y.shape == (2, 12)
    print("  [PyTorch]   x.view(2, -1) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore 张量无 .view()，会失败。"""
    from mindspore import mint
    x = mint.randn(2, 3, 4)
    try:
        y = x.view(2, -1)     # AttributeError: 'Tensor' has no attribute 'view'
        print("  [MindSpore] 1:1 .view() unexpected success")
    except AttributeError as e:
        print("  [MindSpore] 1:1 .view() 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：使用 .reshape() 后运行成功。"""
    from mindspore import mint
    x = mint.randn(2, 3, 4)
    y = x.reshape(2, -1)      # (2, 12)
    assert y.shape == (2, 12)
    print("  [MindSpore] 等价 .reshape(2, -1) OK")


if __name__ == "__main__":
    print("case_view_vs_reshape")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
