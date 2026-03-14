# 接口：x.size() / x.size(dim) → x.shape / x.shape[dim]
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结
# 每文件包含：1 PyTorch 可运行  2 一对一转换 MindSpore 失败  3 等价规避后 MindSpore 成功

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    x = torch.randn(2, 3, 4)
    full = x.size()           # (2, 3, 4)
    dim1 = x.size(1)          # 3
    assert full == (2, 3, 4) and dim1 == 3
    print("  [PyTorch]   x.size() / x.size(1) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换到 MindSpore：直接使用 .size() 会失败。"""
    from mindspore import mint
    x = mint.randn(2, 3, 4)
    try:
        full = x.size()       # PyTorch 写法；MS 可能无 size() 或 size 为属性不可调用
        dim1 = x.size(1)
        print("  [MindSpore] 1:1 .size() unexpected success")
    except (AttributeError, TypeError) as e:
        print("  [MindSpore] 1:1 .size() 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：使用 .shape 后运行成功。"""
    from mindspore import mint
    x = mint.randn(2, 3, 4)
    full = x.shape            # (2, 3, 4)
    dim1 = x.shape[1]         # 3
    assert full == (2, 3, 4) and dim1 == 3
    print("  [MindSpore] 等价 .shape OK")


if __name__ == "__main__":
    print("case_size_vs_shape")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
