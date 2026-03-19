# PyTorch→MindSpore 转换执行检查清单

**使用前提**：开始转换前必须逐项确认，完成后打勾。

## 执行前检查（必须全部通过才能开始）

- [ ] **执行方式确认**：我（当前 LLM）将亲自直接执行所有步骤，不使用 sub agent
- [ ] **文件路径确认**：已定位源文件 `transformers/models/<model>/`
- [ ] **目标路径确认**：已创建 `models/<model>/` 目录结构
- [ ] **技能阅读确认**：已完整阅读本 skill 的"强制执行规则"和"步骤 1-5"
- [ ] **校验工具确认**：已确认 `rg` 或 `grep` 命令可用

## 步骤检查（每步完成后必须自检）

### 步骤 1：解耦完成后
- [ ] `grep -rE "transformers|diffusers" decoupling_code/` 无匹配
- [ ] `grep -r "from \.\.\." decoupling_code/` 无匹配
- [ ] `decoupling_code/utils.py` 已创建且包含 PretrainedConfig/PreTrainedModel

### 步骤 2：PyTorch 测试完成后
- [ ] `pytest models/<model>/test_case -m pytorch -v` 通过
- [ ] 至少有 2 个测试文件：`test_<model>_config.py`, `test_<model>_modeling.py`

### 步骤 3：转换完成后（关键）
- [ ] `rg "torch\.|def forward\(" mindspore_code/` **无匹配**
- [ ] `rg "import torch|from torch" mindspore_code/` **无匹配**
- [ ] `rg "ops\.(cat|matmul|softmax)" mindspore_code/` **无匹配**
- [ ] `rg "nn\.Dense|has_bias" mindspore_code/` **无匹配**
- [ ] 类数量与解耦前一致：`grep -c "^class "`
- [ ] 行数相差 < 15%

### 步骤 4：测试生成完成后
- [ ] 5 个测试文件齐全（config/modeling/mindspore_config/mindspore_modeling/consistency）

### 步骤 5：验证完成后
- [ ] `pytest -m pytorch` 通过
- [ ] `pytest -m mindspore` 通过
- [ ] `pytest -m consistency` 通过（或已记录问题）

## 防错问题（转换中反复自问）

1. 我是否在每个步骤后执行了校验命令？
2. 我是否在没有校验通过的情况下进入了下一步？
3. 我是否使用了 sub agent？如果是，立即停止并转为直接执行。
4. 我是否删除了/合并了任何类或方法？（违反一对一映射）
5. 我是否引入了自定义逻辑而非遵循 API 映射表？

## 发现错误时的处理

如果发现违反了上述任何一条，必须：
1. 立即停止当前工作
2. 回退到上一步的合格状态
3. 修复问题并重新执行校验
4. 校验通过后，再继续下一步

---

**记住**：质量来自严格的自检，不是速度。
