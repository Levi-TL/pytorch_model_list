# 接口：torch.zeros(...) → mint.zeros((...))（形状需为元组）
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    a = torch.zeros(2, 3)           # 多参数
    b = torch.zeros((2, 3))          # 单参数 tuple 也可
    assert a.shape == b.shape == (2, 3)
    print("  [PyTorch]   torch.zeros(2, 3) OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：mint.zeros(2, 3) 可能报错或语义不同，需 tuple。"""
    from mindspore import mint
    try:
        a = mint.zeros(2, 3)         # 部分环境下要求 shape 为 tuple
        if a.shape != (2, 3):
            raise ValueError("shape mismatch")
        print("  [MindSpore] 1:1 mint.zeros(2,3) unexpected success")
    except (TypeError, ValueError) as e:
        print("  [MindSpore] 1:1 mint.zeros(2,3) 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：形状用元组 mint.zeros((2, 3))。"""
    from mindspore import mint
    a = mint.zeros((2, 3))
    assert a.shape == (2, 3)
    print("  [MindSpore] 等价 mint.zeros((2, 3)) OK")


if __name__ == "__main__":
    print("case_zeros_signature")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
