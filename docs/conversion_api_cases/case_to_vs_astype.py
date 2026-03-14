# 接口：x.to(dtype) / x.to(device, dtype) → x.astype(dtype)，device 移除
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    x = torch.randn(2, 3)
    y = x.to(torch.float32)           # 同 dtype 也可
    z = x.to(torch.int32)             # 换 dtype
    assert z.dtype == torch.int32
    # device 用法（仅演示，不强制 GPU）
    t = x.to(torch.float16)
    assert t.dtype == torch.float16
    print("  [PyTorch]   x.to(dtype) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore 张量无 .to()，会失败。"""
    from mindspore import mint
    import mindspore as ms
    x = mint.randn(2, 3)
    try:
        z = x.to(ms.float32)  # AttributeError: 'Tensor' has no attribute 'to'
        print("  [MindSpore] 1:1 .to() unexpected success")
    except AttributeError as e:
        print("  [MindSpore] 1:1 .to() 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：仅改 dtype 用 .astype()，device 不写。"""
    from mindspore import mint
    import mindspore as ms
    x = mint.randn(2, 3)
    z = x.astype(ms.float32)
    w = x.astype(ms.int32)
    assert w.dtype == ms.int32
    print("  [MindSpore] 等价 .astype(dtype) OK")


if __name__ == "__main__":
    print("case_to_vs_astype")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
