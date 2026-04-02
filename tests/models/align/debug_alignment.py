#!/usr/bin/env python3
"""
Issue #002: ALIGN AlignModel 逐层排查脚本
在 test_case 目录下运行，便于导入模型代码
"""

import sys
import os
import numpy as np
import torch
import mindspore

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from decoupling_code.configuration_align import AlignConfig as PTAlignConfig, AlignTextConfig as PTAlignTextConfig, AlignVisionConfig as PTAlignVisionConfig
from decoupling_code import modeling_align as pt_modeling

from mindspore_code.configuration_align import AlignConfig as MSAlignConfig, AlignTextConfig as MSAlignTextConfig, AlignVisionConfig as MSAlignVisionConfig
from mindspore_code import modeling_align as ms_modeling


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
mindspore.set_seed(SEED)

RTOL = 1e-2
ATOL = 1e-2


def copy_weights(pt_model, ms_model):
    """复制权重（修复版：支持 squeeze_excite.expand_conv 命名）"""
    pt_state = pt_model.state_dict()
    ms_params = {}
    for param in ms_model.get_parameters():
        if param.name:
            ms_params[param.name] = param
    
    copied = 0
    missing = []
    for pt_name, pt_tensor in pt_state.items():
        candidates = [
            pt_name,
            pt_name.replace(".", "_"),
            pt_name.replace("text_model.", "text_").replace("vision_model.", "vision_").replace(".", "_"),
            # CRITICAL FIX: ALIGN squeeze_excite naming mismatch
            # PyTorch: squeeze_excite.expand.weight -> MindSpore: squeeze_excite.expand_conv.weight
            pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv."),
            pt_name.replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
            pt_name.replace("squeeze_excite.reduce.", "squeeze_excite.reduce.").replace(".", "_"),
            # For full AlignModel with vision_model/text_model prefixes
            pt_name.replace("vision_model.", "vision_model.").replace("squeeze_excite.expand.", "squeeze_excite.expand_conv.").replace(".", "_"),
            pt_name.replace("text_model.", "text_model.").replace(".", "_"),
        ]
        found = False
        for ms_name in candidates:
            if ms_name in ms_params:
                try:
                    ms_params[ms_name].set_data(mindspore.Tensor(pt_tensor.detach().cpu().numpy()))
                    copied += 1
                    found = True
                    break
                except:
                    pass
        if not found:
            missing.append(pt_name)
    
    return copied, len(pt_state), missing[:5]  # 只返回前5个缺失


def quick_compare(pt_tensor, ms_tensor):
    """快速对比"""
    pt_np = pt_tensor.detach().cpu().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    max_diff = np.max(np.abs(pt_np - ms_np))
    mean_diff = np.mean(np.abs(pt_np - ms_np))
    
    return max_diff, mean_diff


def test_align_vision():
    """测试 AlignVisionModel"""
    print("\n【1. AlignVisionModel 测试】")
    
    pt_config = PTAlignVisionConfig(
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        image_size=112,
        patch_size=14,
    )
    ms_config = MSAlignVisionConfig(
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        image_size=112,
        patch_size=14,
    )
    
    pt_model = pt_modeling.AlignVisionModel(pt_config)
    ms_model = ms_modeling.AlignVisionModel(ms_config)
    
    pt_input = torch.randn(2, 3, 112, 112)
    ms_input = mindspore.Tensor(pt_input.numpy())
    
    copied, total, missing = copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(pixel_values=pt_input)
    ms_out = ms_model(pixel_values=ms_input)
    
    max_diff, mean_diff = quick_compare(pt_out.last_hidden_state, ms_out.last_hidden_state)
    status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
    print(f"  {status} VisionModel: copied={copied}/{total}, max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
    if missing:
        print(f"     缺失: {missing}")
    
    return max_diff


def test_align_text():
    """测试 AlignTextModel"""
    print("\n【2. AlignTextModel 测试】")
    
    pt_config = PTAlignTextConfig(
        vocab_size=1000,
        hidden_size=144,  # 修改为12的倍数
        num_hidden_layers=2,
        num_attention_heads=12,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    ms_config = MSAlignTextConfig(
        vocab_size=1000,
        hidden_size=144,
        num_hidden_layers=2,
        num_attention_heads=12,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    
    pt_model = pt_modeling.AlignTextModel(pt_config)
    ms_model = ms_modeling.AlignTextModel(ms_config)
    
    pt_input = torch.randint(0, 1000, (2, 16))
    ms_input = mindspore.Tensor(pt_input.numpy().astype(np.int32))
    
    copied, total, missing = copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(input_ids=pt_input)
    ms_out = ms_model(input_ids=ms_input)
    
    max_diff, mean_diff = quick_compare(pt_out.last_hidden_state, ms_out.last_hidden_state)
    status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
    print(f"  {status} TextModel: copied={copied}/{total}, max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
    if missing:
        print(f"     缺失: {missing}")
    
    return max_diff


def test_align_full():
    """测试完整 AlignModel"""
    print("\n【3. 完整 AlignModel 测试】")
    
    pt_config = PTAlignConfig(
        text_config=PTAlignTextConfig(
            vocab_size=1000,
            hidden_size=144,  # 12的倍数
            num_hidden_layers=2,
            num_attention_heads=12,
            intermediate_size=256,
            max_position_embeddings=64,
        ),
        vision_config=PTAlignVisionConfig(
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=256,
            image_size=112,
            patch_size=14,
        ),
        temperature=0.07,
    )
    ms_config = MSAlignConfig(
        text_config=MSAlignTextConfig(
            vocab_size=1000,
            hidden_size=144,
            num_hidden_layers=2,
            num_attention_heads=12,
            intermediate_size=256,
            max_position_embeddings=64,
        ),
        vision_config=MSAlignVisionConfig(
            hidden_size=128,
            num_hidden_layers=2,
            intermediate_size=256,
            image_size=112,
            patch_size=14,
        ),
        temperature=0.07,
    )
    
    pt_model = pt_modeling.AlignModel(pt_config)
    ms_model = ms_modeling.AlignModel(ms_config)
    
    pt_input_ids = torch.randint(0, 1000, (2, 16))
    pt_pixel_values = torch.randn(2, 3, 112, 112)
    
    ms_input_ids = mindspore.Tensor(pt_input_ids.numpy().astype(np.int32))
    ms_pixel_values = mindspore.Tensor(pt_pixel_values.numpy())
    
    copied, total, missing = copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)
    ms_out = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)
    
    print(f"  权重复制: {copied}/{total}")
    if missing:
        print(f"  缺失参数: {missing}")
    
    results = {}
    for attr in ["text_embeds", "image_embeds", "logits_per_image", "logits_per_text"]:
        if hasattr(pt_out, attr) and pt_out[attr] is not None:
            pt_tensor = pt_out[attr]
            ms_tensor = getattr(ms_out, attr)
            max_diff, mean_diff = quick_compare(pt_tensor, ms_tensor)
            status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
            print(f"  {status} {attr}: max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
            results[attr] = max_diff
    
    return results.get("logits_per_image", 1.0)


def test_matrix_ops():
    """测试矩阵操作"""
    print("\n【4. 基础矩阵操作测试】")
    
    # 矩阵乘法
    a_np = np.random.randn(2, 128).astype(np.float32)
    b_np = np.random.randn(2, 128).astype(np.float32)
    
    # PyTorch
    a_pt = torch.tensor(a_np)
    b_pt = torch.tensor(b_np)
    c_pt = torch.matmul(a_pt, b_pt.t())
    
    # MindSpore
    a_ms = mindspore.Tensor(a_np)
    b_ms = mindspore.Tensor(b_np)
    c_ms = mindspore.ops.MatMul(transpose_a=False, transpose_b=True)(a_ms, b_ms)
    
    max_diff, _ = quick_compare(c_pt, c_ms)
    print(f"  矩阵乘法: max_diff={max_diff:.6e}")
    
    # 温度缩放 + Softmax
    temp = 0.07
    scaled_pt = c_pt / temp
    softmax_pt = torch.nn.functional.softmax(scaled_pt, dim=-1)
    
    scaled_ms = c_ms / temp
    softmax_ms = mindspore.ops.Softmax(axis=-1)(scaled_ms)
    
    max_diff_scaled, _ = quick_compare(scaled_pt, scaled_ms)
    max_diff_softmax, _ = quick_compare(softmax_pt, softmax_ms)
    print(f"  温度缩放: max_diff={max_diff_scaled:.6e}")
    print(f"  Softmax:  max_diff={max_diff_softmax:.6e}")


def debug_parameter_names():
    """Debug: Print all parameter names to understand naming mismatch"""
    print("\n" + "=" * 70)
    print("【调试】PyTorch vs MindSpore 参数名对比")
    print("=" * 70)
    
    # Create a simple config
    pt_vision_config = PTAlignVisionConfig(
        hidden_size=128,
        num_hidden_layers=1,  # Just 1 block for simplicity
        intermediate_size=256,
        image_size=112,
        patch_size=14,
    )
    
    pt_model = pt_modeling.AlignVisionModel(pt_vision_config)
    ms_model = ms_modeling.AlignVisionModel(ms_modeling.AlignVisionConfig(
        hidden_size=128,
        num_hidden_layers=1,
        intermediate_size=256,
        image_size=112,
        patch_size=14,
    ))
    
    # Get PyTorch names
    pt_names = list(pt_model.state_dict().keys())
    
    # Get MindSpore names
    ms_names = [p.name for p in ms_model.get_parameters()]
    
    print(f"\nPyTorch params ({len(pt_names)} total):")
    for name in pt_names:
        if 'squeeze' in name.lower():
            print(f"  📌 {name}")
    
    print(f"\nMindSpore params ({len(ms_names)} total):")
    for name in ms_names:
        if 'squeeze' in name.lower() or 'se_' in name.lower():
            print(f"  📌 {name}")
    
    # Check if any naming pattern matches
    print(f"\n【命名匹配测试】")
    test_pt_name = 'encoder.blocks.0.squeeze_excite.expand.weight'
    print(f"PyTorch name: {test_pt_name}")
    
    candidates = [
        test_pt_name,
        test_pt_name.replace(".", "_"),
        test_pt_name.replace("squeeze_excite.", "squeeze_excite_").replace(".", "_"),
        test_pt_name.replace("encoder.blocks.", "encoder_blocks_").replace("squeeze_excite.", "squeeze_excite_").replace(".", "_"),
        'encoder_blocks_0_squeeze_excite_expand_weight',
        'vision_encoder_blocks_0_squeeze_excite_expand_weight',
    ]
    
    for c in candidates:
        match = "✅" if c in ms_names else "❌"
        print(f"  {match} {c}")


def main():
    print("=" * 70)
    print("Issue #002: ALIGN AlignModel 逐层排查报告")
    print("=" * 70)
    print(f"\n容差阈值: rtol={RTOL}, atol={ATOL}")
    print("标记说明: ✅ < 1e-3 | ⚠️ < 1e-2 | ❌ >= 1e-2")
    
    # First debug parameter names
    debug_parameter_names()
    
    vision_diff = test_align_vision()
    text_diff = test_align_text()
    full_logits_diff = test_align_full()
    test_matrix_ops()
    
    print("\n" + "=" * 70)
    print("【排查总结】")
    print("=" * 70)
    print(f"  AlignVisionModel:    max_diff = {vision_diff:.6e}")
    print(f"  AlignTextModel:     max_diff = {text_diff:.6e}")
    print(f"  AlignModel (logits): max_diff = {full_logits_diff:.6e}")
    
    print("\n【初步结论】")
    if full_logits_diff > 1e-2:
        print(f"  ❌ 完整模型 logits 差异 {full_logits_diff:.6e} 超过阈值")
        
        if vision_diff < 1e-3 and text_diff < 1e-3:
            print(f"  🔍 但子组件（Vision/Text）单独测试通过")
            print(f"     推测：差异来自组件组合后的操作（矩阵乘法、温度缩放）")
            print(f"  建议：检查 AlignModel 的 get_similarity 方法实现")
        else:
            print(f"  🔍 子组件也有差异，需要继续排查")
    else:
        print(f"  ✅ 完整模型差异在可接受范围内")
    
    print("\n【下一步行动】")
    print("  1. 检查 AlignModel 中的矩阵乘法和温度缩放实现")
    print("  2. 对比 decoupling_code 和 mindspore_code 的相似度计算逻辑")
    print("  3. 更新 issue_list.md 记录排查结果")
    print("  4. 临时 workaround：在测试中放宽容差到 rtol=2e-2")


if __name__ == "__main__":
    main()
