#!/usr/bin/env python3
"""
Issue #: [标题] - MindSpore 与 PyTorch 差异复现
组件: [算子/层名，如 mindspore.nn.LayerNorm]
状态: 待验证 / 已确认

描述:
[详细描述问题现象，如：]
在相同输入和权重下，MindSpore 的 XXX 算子输出与 PyTorch 差异超过预期容差。
具体表现为：...

复现步骤:
1. 运行此脚本
2. 观察输出差异值

预期: 差异 < 1e-4（ rtol=1e-4, atol=1e-4 ）
实际: 差异 > 1e-2
"""

import numpy as np
import torch
import mindspore

# 固定种子确保可重复
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
mindspore.set_seed(SEED)

# 构造输入（根据实际问题调整形状）
INPUT_SHAPE = (2, 16, 64)  # [batch, seq, hidden]
input_np = np.random.randn(*INPUT_SHAPE).astype(np.float32)

# ========== PyTorch 实现 ==========
def test_pytorch():
    """PyTorch 实现"""
    x = torch.tensor(input_np)
    
    # TODO: 添加问题算子的 PyTorch 实现
    # 示例: layer = torch.nn.LayerNorm(64)
    #       output = layer(x)
    
    return output.detach().numpy()

# ========== MindSpore 实现 ==========
def test_mindspore():
    """MindSpore 实现"""
    x = mindspore.Tensor(input_np)
    
    # TODO: 添加问题算子的 MindSpore 实现
    # 示例: layer = mindspore.nn.LayerNorm((64,))
    #       output = layer(x)
    
    return output.asnumpy()

# ========== 对比分析 ==========
def compare():
    """对比输出并分析差异"""
    out_pt = test_pytorch()
    out_ms = test_mindspore()
    
    print("=" * 60)
    print(f"输入形状: {INPUT_SHAPE}")
    print(f"PyTorch 输出形状: {out_pt.shape}")
    print(f"MindSpore 输出形状: {out_ms.shape}")
    
    # 统计信息
    print("\n输出统计:")
    print(f"  PyTorch   - mean: {out_pt.mean():.6f}, std: {out_pt.std():.6f}")
    print(f"  MindSpore - mean: {out_ms.mean():.6f}, std: {out_ms.std():.6f}")
    
    # 差异计算
    abs_diff = np.abs(out_pt - out_ms)
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    
    print(f"\n差异分析:")
    print(f"  最大差异: {max_diff:.6e}")
    print(f"  平均差异: {mean_diff:.6e}")
    
    # 定位最大差异位置
    max_idx = np.unravel_index(np.argmax(abs_diff), out_pt.shape)
    print(f"  最大差异位置: {max_idx}")
    print(f"    PyTorch 值:   {out_pt[max_idx]:.6f}")
    print(f"    MindSpore 值: {out_ms[max_idx]:.6f}")
    
    # 输出前10个值对比
    print(f"\n前10个值对比:")
    for i in range(min(10, out_pt.size)):
        idx = np.unravel_index(i, out_pt.shape)
        diff = abs(out_pt[idx] - out_ms[idx])
        marker = "❌" if diff > 1e-3 else " "
        print(f"  {marker} [{idx}] PT={out_pt[idx]:.6f}, MS={out_ms[idx]:.6f}, diff={diff:.6e}")
    
    # 判定
    print("\n" + "=" * 60)
    THRESHOLD = 1e-3
    if max_diff > THRESHOLD:
        print(f"❌ 差异超过阈值 ({THRESHOLD})，可能是 MindSpore Bug")
        print(f"   建议: 记录到 issue_list.md 并向 MindSpore 社区报告")
    else:
        print(f"✅ 差异在可接受范围内 (< {THRESHOLD})")
    
    return max_diff, mean_diff

if __name__ == "__main__":
    max_diff, mean_diff = compare()
