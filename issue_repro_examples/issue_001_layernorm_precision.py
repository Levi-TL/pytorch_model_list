#!/usr/bin/env python3
"""
Issue #001: MindSpore LayerNorm 与 PyTorch 数值精度差异
组件: mindspore.nn.LayerNorm vs torch.nn.LayerNorm
状态: 待验证 ⏳

描述:
在相同输入和权重下，MindSpore 的 LayerNorm 输出与 PyTorch 存在可测量的数值差异。
当使用 rtol=1e-3, atol=1e-3 容差时，部分测试用例会出现不一致。

复现步骤:
1. 运行此脚本
2. 观察输出差异值和判定结果

预期: 差异 < 1e-4（使用相同权重和输入时）
实际: 差异约为 1e-3 ~ 1e-2 级别

影响: 导致 BERT、BART、ALBERT 等模型的 consistency 测试需要放宽容差到 rtol=1e-2
"""

import numpy as np
import torch
import mindspore

# 固定种子确保可重复
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
mindspore.set_seed(SEED)

# 测试配置（模拟 BERT 的 LayerNorm 参数）
NORMALIZED_SHAPE = (64,)  # hidden_size
EPSILON = 1e-12
BATCH_SIZE = 2
SEQ_LEN = 16
HIDDEN_SIZE = 64

# 构造输入
INPUT_SHAPE = (BATCH_SIZE, SEQ_LEN, HIDDEN_SIZE)
input_np = np.random.randn(*INPUT_SHAPE).astype(np.float32)

print("=" * 70)
print(f"Issue #001: LayerNorm 数值精度差异")
print(f"输入形状: {INPUT_SHAPE}, normalized_shape: {NORMALIZED_SHAPE}, eps: {EPSILON}")
print("=" * 70)

# ========== PyTorch 实现 ==========
def test_pytorch():
    """PyTorch LayerNorm"""
    x = torch.tensor(input_np)
    
    # 创建 LayerNorm（与 BERT 配置相同）
    ln = torch.nn.LayerNorm(HIDDEN_SIZE, eps=EPSILON)
    ln.eval()
    
    with torch.no_grad():
        output = ln(x)
    
    return output.detach().numpy(), ln

# ========== MindSpore 实现 ==========
def test_mindspore():
    """MindSpore LayerNorm"""
    x = mindspore.Tensor(input_np)
    
    # 创建 LayerNorm（与 BERT 配置相同）
    ln = mindspore.nn.LayerNorm((HIDDEN_SIZE,), epsilon=EPSILON)
    
    output = ln(x)
    
    return output.asnumpy(), ln

# ========== 对比分析 ==========
def compare():
    """对比 PyTorch 和 MindSpore 的输出"""
    out_pt, ln_pt = test_pytorch()
    out_ms, ln_ms = test_mindspore()
    
    print(f"\n【输出统计】")
    print(f"PyTorch   - shape: {out_pt.shape}, mean: {out_pt.mean():.6f}, std: {out_pt.std():.6f}")
    print(f"MindSpore - shape: {out_ms.shape}, mean: {out_ms.mean():.6f}, std: {out_ms.std():.6f}")
    
    # 差异计算
    abs_diff = np.abs(out_pt - out_ms)
    max_diff = np.max(abs_diff)
    mean_diff = np.mean(abs_diff)
    
    print(f"\n【差异分析】")
    print(f"  最大绝对差异: {max_diff:.6e}")
    print(f"  平均绝对差异: {mean_diff:.6e}")
    
    # 相对差异
    rel_diff = abs_diff / (np.abs(out_pt) + 1e-8)
    max_rel_diff = np.max(rel_diff)
    print(f"  最大相对差异: {max_rel_diff:.6e}")
    
    # 定位最大差异位置
    max_idx = np.unravel_index(np.argmax(abs_diff), out_pt.shape)
    print(f"\n【最大差异位置】")
    print(f"  索引: {max_idx}")
    print(f"  PyTorch 值:   {out_pt[max_idx]:.8f}")
    print(f"  MindSpore 值: {out_ms[max_idx]:.8f}")
    print(f"  绝对差异:     {abs_diff[max_idx]:.8e}")
    
    # 输出前10个值对比
    print(f"\n【前10个值对比】")
    flat_size = out_pt.size
    for i in range(min(10, flat_size)):
        idx = np.unravel_index(i, out_pt.shape)
        diff = abs_diff[idx]
        rel = rel_diff[idx]
        # 标记超过阈值的
        marker = "❌" if diff > 1e-3 else " "
        print(f"  {marker} [{idx}] PT={out_pt[idx]:.8f}, MS={out_ms[idx]:.8f}, "
              f"diff={diff:.4e}, rel={rel:.4e}")
    
    # 容差判定
    print("\n" + "=" * 70)
    print("【容差判定】")
    
    thresholds = [
        (1e-4, "严格 (rtol=1e-4, 科学计算级别)"),
        (1e-3, "中等 (rtol=1e-3, 深度学习训练级别)"),
        (1e-2, "宽松 (rtol=1e-2, 推理部署级别)"),
    ]
    
    for threshold, desc in thresholds:
        status = "✅ 通过" if max_diff < threshold else "❌ 不通过"
        print(f"  {status} {desc}: max_diff={max_diff:.4e} vs threshold={threshold:.0e}")
    
    print("\n【结论】")
    if max_diff < 1e-4:
        print("  ✅ 差异在严格容差内，数值一致性良好")
    elif max_diff < 1e-3:
        print("  ⚠️  差异在训练可接受范围，但严格测试会失败")
    else:
        print("  ❌ 差异较大，可能影响模型精度一致性")
        print(f"     建议将 consistency 测试容差调整为 rtol=1e-2, atol=1e-2")
    
    return {
        'max_diff': max_diff,
        'mean_diff': mean_diff,
        'max_rel_diff': max_rel_diff,
        'pytorch_output': out_pt,
        'mindspore_output': out_ms,
    }

# ========== 保存结果供分析 ==========
def save_results(results, save_dir="/tmp/issue_001"):
    """保存结果用于深度分析"""
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    np.save(f"{save_dir}/input.npy", input_np)
    np.save(f"{save_dir}/pytorch_output.npy", results['pytorch_output'])
    np.save(f"{save_dir}/mindspore_output.npy", results['mindspore_output'])
    np.save(f"{save_dir}/diff.npy", 
            np.abs(results['pytorch_output'] - results['mindspore_output']))
    
    # 保存元数据
    with open(f"{save_dir}/meta.txt", "w") as f:
        f.write(f"Issue #001: LayerNorm 精度差异\n")
        f.write(f"max_diff: {results['max_diff']:.8e}\n")
        f.write(f"mean_diff: {results['mean_diff']:.8e}\n")
        f.write(f"max_rel_diff: {results['max_rel_diff']:.8e}\n")
    
    print(f"\n【结果保存】")
    print(f"  结果已保存到: {save_dir}/")
    print(f"  - input.npy: 输入数据")
    print(f"  - pytorch_output.npy: PyTorch 输出")
    print(f"  - mindspore_output.npy: MindSpore 输出")
    print(f"  - diff.npy: 绝对差异")
    print(f"  - meta.txt: 元数据")

if __name__ == "__main__":
    results = compare()
    save_results(results)
    
    print("\n" + "=" * 70)
    print("参考:")
    print("  - issue_list.md: MindSpore 问题登记表")
    print("  - docs/MINDSPORE_BUG_DISCOVERY_GUIDE.md: Bug 发现与诊断指南")
    print("=" * 70)
