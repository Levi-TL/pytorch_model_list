# 问题 1：return_dict 重复传入
# 场景：BLIP-2 中 get_image_features 调用 vision_model(pixel_values, return_dict=True, **kwargs)，
#       当 construct 的 kwargs 经 MindSpore nn.Cell 透传后也含 return_dict 时，会报 duplicate
# 本示例模拟：父函数将 return_dict 放入 kwargs 后传给子函数，子函数同时显式传 return_dict
# 结果：PyTorch 正常（或同样报错，取决于调用方式）；MindSpore 在完整模型调用链中报错
# 运行 models/blip_2 的 Blip2ForConditionalGeneration 可复现（修复前）
def run_pytorch():
    import torch.nn as nn
    import torch
    class Child(nn.Module):
        def forward(self, x, return_dict=True, **kwargs):
            return {"out": x}
    class Parent(nn.Module):
        def __init__(self):
            super().__init__()
            self.child = Child()
        def forward(self, x, return_dict=True, **kwargs):
            return self.child(x, return_dict=return_dict, **kwargs)
    m = Parent()
    o = m(torch.randn(2, 3), return_dict=True)
    print("PyTorch OK (无重复):", type(o))

def run_mindspore():
    import mindspore.nn as nn
    import mindspore.mint as mint
    class Child(nn.Cell):
        def construct(self, x, return_dict=True, **kwargs):
            return {"out": x}
    class Parent(nn.Cell):
        def __init__(self):
            super().__init__()
            self.child = Child()
        def construct(self, x, return_dict=True, **kwargs):
            return self.child(x, return_dict=return_dict, **kwargs)
    m = Parent()
    o = m(mint.randn(2, 3), return_dict=True)
    print("MindSpore OK (无重复):", type(o))

if __name__ == "__main__":
    print("=== PyTorch ===")
    run_pytorch()
    print("\n=== MindSpore ===")
    try:
        run_mindspore()
    except Exception as e:
        print("FAILED:", type(e).__name__, str(e)[:150])
