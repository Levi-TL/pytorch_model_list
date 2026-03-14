# 接口：x.permute(2, 0, 3, 1, 4) → x.transpose(2, 0, 3, 1, 4)
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结（正索引轴序）

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    x = torch.randn(2, 3, 4, 5, 6)
    y = x.permute(2, 0, 3, 1, 4)   # 轴顺序
    assert y.shape == (4, 2, 5, 3, 6)
    print("  [PyTorch]   x.permute(2,0,3,1,4) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore 张量无 .permute()，会失败。"""
    from mindspore import mint
    x = mint.randn(2, 3, 4, 5, 6)
    try:
        y = x.permute(2, 0, 3, 1, 4)  # AttributeError: 'Tensor' has no attribute 'permute'
        print("  [MindSpore] 1:1 .permute() unexpected success")
    except AttributeError as e:
        print("  [MindSpore] 1:1 .permute() 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：用 transpose(轴顺序) 实现相同维度重排。"""
    from mindspore import mint
    x = mint.randn(2, 3, 4, 5, 6)
    y = x.transpose(2, 0, 3, 1, 4)   # 同轴序
    assert y.shape == (4, 2, 5, 3, 6)
    print("  [MindSpore] 等价 .transpose(2,0,3,1,4) OK")


if __name__ == "__main__":
    print("case_permute_vs_transpose")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
