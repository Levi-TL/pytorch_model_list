# 问题 2：ModelOutput 整数索引 output[0]
# 场景：PyTorch ModelOutput 支持 output[0] 取第一个字段；MindSpore 侧常见实现用 getattr(self,k) 不支持整数 k
# PyTorch：运行成功  MindSpore：getattr(): attribute name must be string

def run_pytorch():
    import torch
    class ModelOutput:
        def __init__(self, **kw):
            for k, v in kw.items(): setattr(self, k, v)
        def __getitem__(self, k):
            if isinstance(k, int):
                keys = [x for x in self.__dict__ if not x.startswith("_")]
                return getattr(self, keys[k])
            return getattr(self, k)
    o = ModelOutput(a=torch.randn(2, 3), b=torch.randn(2, 4))
    print("PyTorch OK: o[0] shape =", o[0].shape)

def run_mindspore():
    import mindspore.mint as mint
    class ModelOutput:
        def __init__(self, **kw):
            for k, v in kw.items(): setattr(self, k, v)
        def __getitem__(self, k):
            return getattr(self, k)
    o = ModelOutput(a=mint.randn(2, 3), b=mint.randn(2, 4))
    first = o[0]
    print("MindSpore OK:", first.shape)

if __name__ == "__main__":
    print("=== PyTorch ===")
    run_pytorch()
    print("\n=== MindSpore ===")
    try:
        run_mindspore()
    except Exception as e:
        print("FAILED:", type(e).__name__, str(e)[:150])
