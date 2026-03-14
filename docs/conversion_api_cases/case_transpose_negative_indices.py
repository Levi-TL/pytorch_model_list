# 接口：key.transpose(-1, -2)（4D）→ key.transpose(0, 1, 3, 2)
# 对应文档：BLIP2_PYTORCH_MINSPORE_CONVERSION_DIFF.md 十二、总结（负索引需换算）

def run_pytorch():
    """1. PyTorch：可运行成功。"""
    import torch
    # 4D: (batch, heads, seq, head_dim)，交换最后两维
    key = torch.randn(2, 4, 8, 16)
    key_t = key.transpose(-1, -2)   # (2, 4, 16, 8)
    assert key_t.shape == (2, 4, 16, 8)
    print("  [PyTorch]   key.transpose(-1, -2) 4D OK")


def run_mindspore_direct_fail():
    """2. 一对一转换：MindSpore transpose 对负索引支持不一致或报错。"""
    from mindspore import mint
    key = mint.randn(2, 4, 8, 16)
    try:
        key_t = key.transpose(-1, -2)   # 可能不支持负索引或结果与 PyTorch 不一致
        if key_t.shape != (2, 4, 16, 8):
            raise ValueError("shape mismatch")
        print("  [MindSpore] 1:1 transpose(-1,-2) unexpected success")
    except (AttributeError, TypeError, ValueError) as e:
        print("  [MindSpore] 1:1 transpose(-1,-2) 预期失败:", type(e).__name__, str(e)[:60])


def run_mindspore_equivalent_ok():
    """3. 等价规避：4D 时 -1,-2 即交换轴 2 与 3，改为 transpose(0, 1, 3, 2)。"""
    from mindspore import mint
    key = mint.randn(2, 4, 8, 16)
    key_t = key.transpose(0, 1, 3, 2)   # 最后两维交换：(2,4,8,16)->(2,4,16,8)
    assert key_t.shape == (2, 4, 16, 8)
    print("  [MindSpore] 等价 .transpose(0,1,3,2) OK")


if __name__ == "__main__":
    print("case_transpose_negative_indices")
    try:
        run_pytorch()
    except ImportError:
        print("  [PyTorch]   skip (torch not installed)")
    run_mindspore_direct_fail()
    run_mindspore_equivalent_ok()
