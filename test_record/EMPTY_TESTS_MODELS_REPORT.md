# 空跑测试模型列表（需要重新生成测试）

## 问题说明

这些模型的测试文件是由 `tools/convert_pipeline.py` 生成的极简测试，**只检查文件存在性，没有实际的 forward/construct 测试调用**。

根据 `test-case-generation` Skill 规范，测试应该包含：
- Config 测试（合并到 modeling 文件）
- Modeling 测试（包含实际的 model.forward() / model.construct() 调用）
- 一致性测试（数值对比）

## 受影响模型列表（共 41 个）

| 序号 | 模型名称 | 状态 |
|------|----------|------|
| 1 | bamba | 空跑 |
| 2 | bark | 空跑 |
| 3 | blenderbot | 空跑 |
| 4 | blip | 空跑 |
| 5 | bloom | 空跑 |
| 6 | bros | 空跑 |
| 7 | camembert | 空跑 |
| 8 | canine | 空跑 |
| 9 | chameleon | 空跑 |
| 10 | chinese_clip | 空跑 |
| 11 | clap | 空跑 |
| 12 | clip | 空跑 |
| 13 | clipseg | 空跑 |
| 14 | codegen | 空跑 |
| 15 | cohere | 空跑 |
| 16 | cohere2 | 空跑 |
| 17 | cohere2_vision | 空跑 |
| 18 | colmodernvbert | 空跑 |
| 19 | colpali | 空跑 |
| 20 | colqwen2 | 空跑 |
| 21 | conditional_detr | 空跑 |
| 22 | convbert | 空跑 |
| 23 | convnextv2 | 空跑 |
| 24 | cpmant | 空跑 |
| 25 | csm | 空跑 |
| 26 | ctrl | 空跑 |
| 27 | cvt | 空跑 |
| 28 | cwm | 空跑 |
| 29 | dab_detr | 空跑 |
| 30 | dac | 空跑 |
| 31 | data2vec | 空跑 |
| 32 | dbrx | 空跑 |
| 33 | deberta_v2 | 空跑 |
| 34 | decision_transformer | 空跑 |
| 35 | deepseek_v2 | 空跑 |
| 36 | deepseek_v3 | 空跑 |
| 37 | deepseek_vl | 空跑 |
| 38 | detr | 空跑 |
| 39 | d_fine | 空跑 |
| 40 | glm | 空跑 |
| 41 | llama | 空跑 |

## 空跑测试特征

这些测试文件只包含：

```python
@pytest.mark.pytorch
def test_modeling_file_exists():
    assert (BASE / 'modeling_xxx.py').exists()

@pytest.mark.mindspore
def test_ms_modeling_file_exists():
    assert (BASE / 'modeling_xxx.py').exists()
```

**问题**：没有实际的模型 forward/construct 调用，无法验证代码正确性。

## 修复方案

使用 `test-case-generation` Skill 重新生成测试：

```bash
# 为单个模型重新生成测试
# 参考: .cursor/skills/test-case-generation/SKILL.md
# 1. 删除现有的空跑测试文件
rm models/<model>/test_case/test_<model>_config.py
rm models/<model>/test_case/test_<model>_mindspore_config.py
rm models/<model>/test_case/test_<model>_modeling.py
rm models/<model>/test_case/test_<model>_mindspore_modeling.py
rm models/<model>/test_case/test_pytorch_mindspore_consistency.py

# 2. 使用 Skill 生成正确的 3 个测试文件
# - test_<model>_modeling.py (包含 config + modeling 测试)
# - test_<model>_mindspore_modeling.py (包含 config + modeling 测试)
# - test_pytorch_mindspore_consistency.py (一致性测试)
```

## 根本原因

`tools/convert_pipeline.py` 脚本自己硬编码了极简的测试生成逻辑，没有使用 `test-case-generation` Skill 的规范。

该脚本已于 2026-04-02 被删除。

## 预防措施

1. **禁止使用自动化脚本生成测试**，必须使用 Skill 规范
2. **添加验证检查**，确保测试包含实际的 forward/construct 调用
3. **Code Review 时检查**测试文件是否只包含 `test_modeling_file_exists`

---
生成日期: $(date)
