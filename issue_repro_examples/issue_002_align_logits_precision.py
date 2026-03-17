#!/usr/bin/env python3
"""
Issue #002: ALIGN AlignModel logits_per_image 数值差异
组件: mindspore.nn / torch.nn (矩阵乘法、归一化、温度缩放)
状态: 待验证 ⏳

描述:
完整 AlignModel 一致性测试中，logits_per_image 输出差异约 1.6%，
超过 rtol=1e-2 容差。需要逐层定位具体差异来源。

复现步骤:
1. 运行此脚本进行逐层排查
2. 观察各组件输出差异
3. 定位最大差异层
"""

import sys
import os
import numpy as np
import torch
import mindspore

# 添加模型路径
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'align', 'decoupling_code'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models', 'align', 'mindspore_code'))

from configuration_align import AlignConfig as PTAlignConfig, AlignTextConfig as PTAlignTextConfig, AlignVisionConfig as PTAlignVisionConfig
import modeling_align as pt_modeling

from configuration_align import AlignConfig as MSAlignConfig, AlignTextConfig as MSAlignTextConfig, AlignVisionConfig as MSAlignVisionConfig
import modeling_align as ms_modeling


SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
mindspore.set_seed(SEED)


def copy_weights(pt_model, ms_model):
    """复制权重"""
    pt_state = pt_model.state_dict()
    ms_params = {}
    for param in ms_model.get_parameters():
        if param.name:
            ms_params[param.name] = param
    
    copied = 0
    for pt_name, pt_tensor in pt_state.items():
        candidates = [
            pt_name,
            pt_name.replace(".", "_"),
            pt_name.replace("text_model.", "text_").replace(".", "_"),
            pt_name.replace("vision_model.", "vision_").replace(".", "_"),
        ]
        for ms_name in candidates:
            if ms_name in ms_params:
                try:
                    ms_params[ms_name].set_data(mindspore.Tensor(pt_tensor.detach().cpu().numpy()))
                    copied += 1
                    break
                except:
                    pass
    return copied, len(pt_state)


def quick_compare(pt_tensor, ms_tensor, name="output"):
    """快速对比"""
    pt_np = pt_tensor.detach().cpu().numpy() if hasattr(pt_tensor, 'detach') else pt_tensor
    ms_np = ms_tensor.asnumpy() if hasattr(ms_tensor, 'asnumpy') else ms_tensor
    
    max_diff = np.max(np.abs(pt_np - ms_np))
    mean_diff = np.mean(np.abs(pt_np - ms_np))
    
    return max_diff, mean_diff


def test_component(component_name, pt_model, ms_model, pt_input_fn, ms_input_fn):
    """测试单个组件"""
    # 复制权重
    copied, total = copy_weights(pt_model, ms_model)
    
    # 准备输入
    pt_input = pt_input_fn()
    ms_input = ms_input_fn(pt_input)
    
    # 前向
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(pt_input)
    ms_out = ms_model(ms_input)
    
    # 对比
    max_diff, mean_diff = quick_compare(pt_out, ms_out, component_name)
    
    status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
    print(f"  {status} {component_name}: copied={copied}/{total}, max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
    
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
    
    # 准备输入
    pt_input = torch.randn(2, 3, 112, 112)
    ms_input = mindspore.Tensor(pt_input.numpy())
    
    copied, total = copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(pixel_values=pt_input)
    ms_out = ms_model(pixel_values=ms_input)
    
    max_diff, mean_diff = quick_compare(pt_out.last_hidden_state, ms_out.last_hidden_state)
    status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
    print(f"  {status} VisionModel: copied={copied}/{total}, max_diff={max_diff:.6e}")
    
    return max_diff


def test_align_text():
    """测试 AlignTextModel"""
    print("\n【2. AlignTextModel 测试】")
    
    pt_config = PTAlignTextConfig(
        vocab_size=1000,
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    ms_config = MSAlignTextConfig(
        vocab_size=1000,
        hidden_size=128,
        num_hidden_layers=2,
        intermediate_size=256,
        max_position_embeddings=64,
    )
    
    pt_model = pt_modeling.AlignTextModel(pt_config)
    ms_model = ms_modeling.AlignTextModel(ms_config)
    
    pt_input = torch.randint(0, 1000, (2, 16))
    ms_input = mindspore.Tensor(pt_input.numpy().astype(np.int32))
    
    copied, total = copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(input_ids=pt_input)
    ms_out = ms_model(input_ids=ms_input)
    
    max_diff, mean_diff = quick_compare(pt_out.last_hidden_state, ms_out.last_hidden_state)
    status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
    print(f"  {status} TextModel: copied={copied}/{total}, max_diff={max_diff:.6e}")
    
    return max_diff


def test_align_full():
    """测试完整 AlignModel"""
    print("\n【3. 完整 AlignModel 测试】")
    
    pt_config = PTAlignConfig(
        text_config=PTAlignTextConfig(
            vocab_size=1000,
            hidden_size=128,
            num_hidden_layers=2,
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
            hidden_size=128,
            num_hidden_layers=2,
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
    
    copied, total = copy_weights(pt_model, ms_model)
    
    pt_model.eval()
    with torch.no_grad():
        pt_out = pt_model(input_ids=pt_input_ids, pixel_values=pt_pixel_values)
    ms_out = ms_model(input_ids=ms_input_ids, pixel_values=ms_pixel_values)
    
    # 对比各输出
    print(f"  权重复制: {copied}/{total}")
    
    for attr in ["text_embeds", "image_embeds", "logits_per_image", "logits_per_text"]:
        if hasattr(pt_out, attr) and pt_out[attr] is not None:
            pt_tensor = pt_out[attr]
            ms_tensor = getattr(ms_out, attr)
            max_diff, mean_diff = quick_compare(pt_tensor, ms_tensor, attr)
            status = "✅" if max_diff < 1e-3 else ("⚠️" if max_diff < 1e-2 else "❌")
            print(f"  {status} {attr}: max_diff={max_diff:.6e}, mean_diff={mean_diff:.6e}")
    
    # 返回最大差异（用于后续分析）
    return quick_compare(pt_out.logits_per_image, ms_out.logits_per_image)[0]


def test_temperature_scaling():
    """测试温度缩放操作"""
    print("\n【4. 温度缩放 (Temperature Scaling) 测试】")
    
    # 创建相同的 logits
    logits_np = np.random.randn(2, 2).astype(np.float32) * 10  # 较大值测试稳定性
    temperature = 0.07
    
    # PyTorch
    logits_pt = torch.tensor(logits_np)
    scaled_pt = logits_pt / temperature
    softmax_pt = torch.nn.functional.softmax(scaled_pt, dim=-1)
    
    # MindSpore
    logits_ms = mindspore.Tensor(logits_np)
    scaled_ms = logits_ms / temperature
    softmax_ms = mindspore.ops.Softmax(axis=-1)(scaled_ms)
    
    max_diff_scaled, _ = quick_compare(scaled_pt, scaled_ms)
    max_diff_softmax, _ = quick_compare(softmax_pt, softmax_ms)
    
    print(f"  温度缩放: max_diff={max_diff_scaled:.6e}")
    print(f"  Softmax:  max_diff={max_diff_softmax:.6e}")
    
    return max_diff_scaled, max_diff_softmax


def test_matrix_multiplication():
    """测试矩阵乘法（对比学习中的相似度计算）"""
    print("\n【5. 矩阵乘法 (Image-Text Similarity) 测试】")
    
    # 创建相同的 embeddings
    text_embeds_np = np.random.randn(2, 128).astype(np.float32)
    image_embeds_np = np.random.randn(2, 128).astype(np.float32)
    
    # L2 归一化
    text_embeds_np = text_embeds_np / np.linalg.norm(text_embeds_np, axis=1, keepdims=True)
    image_embeds_np = image_embeds_np / np.linalg.norm(image_embeds_np, axis=1, keepdims=True)
    
    # PyTorch
    text_pt = torch.tensor(text_embeds_np)
    image_pt = torch.tensor(image_embeds_np)
    logits_pt = torch.matmul(image_pt, text_pt.t())
    
    # MindSpore
    text_ms = mindspore.Tensor(text_embeds_np)
    image_ms = mindspore.Tensor(image_embeds_np)
    logits_ms = mindspore.ops.MatMul(transpose_a=False, transpose_b=True)(image_ms, text_ms)
    
    max_diff, _ = quick_compare(logits_pt, logits_ms)
    print(f"  矩阵乘法: max_diff={max_diff:.6e}")
    
    return max_diff


def main():
    print("=" * 70)
    print("Issue #002: ALIGN AlignModel 逐层排查")
    print("=" * 70)
    
    results = {
        "vision": test_align_vision(),
        "text": test_align_text(),
        "full_model": test_align_full(),
        "temperature": test_temperature_scaling(),
        "matmul": test_matrix_multiplication(),
    }
    
    print("\n" + "=" * 70)
    print("【排查总结】")
    print("=" * 70)
    
    for name, diff in results.items():
        if isinstance(diff, tuple):
            diff_str = f"{diff[0]:.6e}, {diff[1]:.6e}"
        else:
            diff_str = f"{diff:.6e}"
        print(f"  {name}: {diff_str}")
    
    print("\n【初步结论】")
    full_diff = results["full_model"]
    if full_diff > 1e-2:
        print(f"  ❌ 完整模型差异 {full_diff:.6e} 超过阈值")
        print(f"     建议继续排查各子组件，定位差异来源")
    else:
        print(f"  ✅ 完整模型差异在可接受范围内")
    
    print("\n【下一步行动】")
    print("  1. 如果子组件都通过但完整模型失败 → 检查组件间交互")
    print("  2. 如果某子组件失败 → 继续拆解该组件")
    print("  3. 更新 issue_list.md 记录排查结果")


if __name__ == "__main__":
    main()
