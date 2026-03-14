# 接口：x.expand(...) → mint.broadcast_to(x, target_shape)；expand((1, -1)) → reshape(1, -1)
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    x = torch.randn(3, 4)
    y = x.expand(2, 3, 4)           # 首维 broadcast：(3,4)->(2,3,4)
    assert y.shape == (2, 3, 4)
    w = torch.randn(1, 4)
    z = w.expand((1, -1))           # (1, 4)，-1 表示保持该维
    assert z.shape == (1, 4)
    print("  [PyTorch]   x.expand(...) / expand((1,-1)) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore 张量无 .expand()，会失败。"""
    from mindspore import mint
    x = mint.randn(3, 4)
    try:
        y = x.expand(2,3,4)       # AttributeError: 'Tensor' has no attribute 'expand'
        print("  [MindSpore] 1:1 .expand() unexpected success")
        assert y.shape == (2,3,4)
    except AttributeError as e:
        print("  [MindSpore] 1:1 .expand() 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：用 mint.broadcast_to(x, shape)；expand((1,-1)) 用 reshape(1, -1)。"""
    from mindspore import mint
    x = mint.randn(3, 4)
    # (3,4) -> (2,3,4) 需先增维再 broadcast：等价于 x.unsqueeze(0).expand(2,3,4)
    x1 = x.reshape(1, 3, 4)
    y = mint.broadcast_to(x1, (2, 3, 4))
    assert y.shape == (2, 3, 4)
    # expand((1, -1)) 等价于首维 1、其余不变，此处 (3,4)->(1,4) 用 reshape
    z = x.reshape(1, -1)            # (1, 12)；若原意是 (1,4) 则需 x[:, :].reshape(1, 4) 等
    # 更贴近 expand((1,-1)) 的语义：保持最后一维，第一维为 1（对 (3,4) 即 (1,4)）
    z2 = mint.broadcast_to(x[0:1], (1, 4))  # (1, 4)
    assert z2.shape == (1, 4)
    print("  [MindSpore] 等价 broadcast_to / reshape OK")


if __name__ == "__main__":
    print("case_expand_vs_broadcast_to")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
