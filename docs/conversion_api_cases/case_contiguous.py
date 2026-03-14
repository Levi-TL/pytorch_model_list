# 接口：x.contiguous() → x.copy() 或删除
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    x = torch.randn(2, 3).transpose(0, 1)  # 可能非连续
    y = x.contiguous()                      # 得到连续张量
    assert y.is_contiguous()
    print("  [PyTorch]   x.contiguous() OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore 张量无 .contiguous()，会失败。"""
    from mindspore import mint
    x = mint.randn(2, 3).transpose(1, 0)
    try:
        y = x.contiguous()    # AttributeError: 'Tensor' has no attribute 'contiguous'
        print("  [MindSpore] 1:1 .contiguous() unexpected success")
    except AttributeError as e:
        print("  [MindSpore] 1:1 .contiguous() 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：删除或需连续拷贝时用 .copy()，此处用 copy 得到连续副本。"""
    from mindspore import mint
    x = mint.randn(2, 3).transpose(1, 0)
    y = x.copy()             # MindSpore 无“非连续”概念，需连续时用 copy
    assert y.shape == x.shape
    print("  [MindSpore] 等价 .copy() OK")


if __name__ == "__main__":
    print("case_contiguous")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
