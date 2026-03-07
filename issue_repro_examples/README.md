# MindSpore 问题复现示例

同一使用场景下，PyTorch 运行成功、MindSpore 执行失败的对比示例。

| 脚本 | 问题 | PyTorch | MindSpore |
|------|------|---------|-----------|
| issue_1_return_dict.py | return_dict 重复传入 | OK | 完整 BLIP-2 调用链中失败 |
| issue_2_model_output_index.py | ModelOutput[0] 整数索引 | OK | FAILED |
| issue_3_tensor_all_axis.py | tensor.all(axis=-1) 归约 | OK | 可能返回标量（版本相关） |
| issue_4_masked_scatter.py | masked_scatter / where 替代 | OK | FAILED |
| issue_5_cat_axis_keyword.py | mint.cat(axis=1) 关键字 | OK | FAILED |

运行方式：`python issue_repro_examples/issue_N_*.py`
