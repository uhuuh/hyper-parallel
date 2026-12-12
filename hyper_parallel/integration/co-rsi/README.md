# HF MFU 优化

```bash
./run.sh /path/to/new-output [/path/to/source]
```

默认源码为 `/home/hzk/rsi-1130/hyper-parallel`。输出目录须与源码分开。任务与约束保存为输出根目录的 `task.json` 和 `constraints.md`。

1. **精度准备**在 `precision/source/` 的源码副本中直接调用一次 Codex，按 [HF 模型嵌入技能](../../../.agent/skills/hf-model-integration/SKILL.md) 完成 S0–S3。控制器校验阶段清单、证据文件、执行 adapter 和[计划](templates/plan.json)。
2. **性能 Run**使用通过校验的源码副本。Train 采 profile，Val 检查精度并筛选候选，Test 独立复测。性能 Run 使用精度准备后的剩余预算。评测见[证据协议](evidence.md)。

完整提示词保存在对应阶段的 `prompts/<session_id>/prompt.md`。精度准备的事件与标准错误分别保存在 `precision/chat.jsonl` 和 `precision/stderr.log`。
