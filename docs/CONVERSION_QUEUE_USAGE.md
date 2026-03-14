# 转换队列使用说明

用于在**不用 Agent** 的前提下，通过 skill 批量转换模型。每次由 LLM 读取队列与状态，按 skill 执行单个模型转换。

## 文件说明

### CONVERSION_QUEUE.txt

- **位置**：`models/CONVERSION_QUEUE.txt`
- **格式**：每行一个模型目录名
- **规则**：`#` 开头的行和空行被忽略
- **对应关系**：每行 `xxx` 对应 `transformers/models/xxx/`

### CONVERSION_STATUS.json

- **位置**：`models/CONVERSION_STATUS.json`
- **格式**：JSON，每个模型一个 key

```json
{
  "模型名": {
    "status": "pending | in_progress | done | skipped | failed",
    "source_path": "transformers 源路径",
    "output_path": "models/<模型名>",
    "note": "可选说明",
    "completed_at": "完成时间（status=done 时）",
    "error": "失败原因（status=failed 时）"
  }
}
```

| status     | 含义           |
|-----------|----------------|
| `pending` | 待转换         |
| `in_progress` | 转换进行中（可选，会话中标记） |
| `done`    | 已完成         |
| `skipped` | 已跳过         |
| `failed`  | 转换失败       |

## 使用方式

1. **继续下一个**：对 LLM 说：
   > 用 pytorch-mindspore-conversion skill 继续转换队列中的下一个模型

2. **转换接下来 N 个**：对 LLM 说：
   > 用 skill 转换队列中接下来的 3 个模型

3. **指定模型**：对 LLM 说：
   > 用 skill 转换 afmoe 模型

## LLM 处理逻辑（简要）

1. 读取 `CONVERSION_QUEUE.txt` 得到有序模型列表
2. 读取 `CONVERSION_STATUS.json` 得到各模型状态
3. 找到下一个 `status != done` 且 `status != skipped` 的模型
4. 按 skill 5 步执行：解耦 → PyTorch 测例 → 转换 → 测例生成 → 验证
5. 更新 `CONVERSION_STATUS.json` 中该模型的 `status`、`completed_at` 等

## 参考

- Skill：`.cursor/skills/pytorch-mindspore-conversion/SKILL.md`
- 映射规则：`PyTorch_MindSpore_API_MAPPING.md`
- 参考示例：`models/blip_2/`
