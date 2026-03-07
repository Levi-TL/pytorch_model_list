"""
问题 4：masked_scatter 与 where 的语义差异
场景：PyTorch masked_scatter 可将 source 按 mask 散布到目标；MindSpore 无 masked_scatter，
     用 where(cond, x, y) 替代时要求 x、y 形状可 broadcast，二者不同
PyTorch：运行成功
MindSpore：where 对不等长序列 broadcast 失败
"""

def run_pytorch():
    import torch
    # 模拟：image_features (2, 32, 2560)，text_embeds (2, 8, 2560)，mask 指定散布位置
    target = torch.randn(2, 8, 2560)
    source = torch.randn(2, 32, 2560)
    mask = torch.ones(2, 8, 2560, dtype=torch.bool)  # 散布前 8*2560 个元素
    out = target.masked_scatter(mask, source)
    print("PyTorch OK: masked_scatter 完成, out.shape =", out.shape)

def run_mindspore():
    import mindspore.mint as mint
    import mindspore
    # 等价的 where 需要 x、y 形状一致；MindSpore 无 masked_scatter
    x = mint.randn(2, 32, 2560)
    y = mint.randn(2, 8, 2560)
    mask = mint.ones((2, 8, 2560)) > 0
    out = mint.where(mask, x, y)  # x (2,32,2560) 与 y (2,8,2560) 无法 broadcast
    print("MindSpore OK: out.shape =", out.shape)

if __name__ == "__main__":
    print("=== PyTorch (masked_scatter) ===")
    run_pytorch()
    print("\n=== MindSpore (where 替代) ===")
    try:
        run_mindspore()
    except Exception as e:
        print("MindSpore FAILED:", type(e).__name__, str(e)[:150])
