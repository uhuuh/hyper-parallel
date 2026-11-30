# Autoresearch 使用说明

Autoresearch 用 Git 提交来固定每轮被测的代码。Agent 选候选、修改目标文件并决定何时停止。控制器执行门禁和性能测量，记录结果，并根据结果保留或恢复目标文件。

## 一、使用准备

以降低一个算子的耗时为例，先准备以下内容。

| 准备项 | 内容 |
| --- | --- |
| **目标文件** | 明确候选允许修改哪些文件，例如 `src/operator.py`。基线应是已提交的代码。开始候选实验时，实验目录之外的未提交改动只应出现在声明的目标文件中。 |
| **性能测量脚本** | 固定输入形状、dtype 和计时口径，输出 `total_ms=12.34` 之类的指标。默认按耗时越低越好比较。 |
| **正确性门禁** | 用相同输入与参考实现比对输出。涉及训练时检查梯度。验证失败时以非零状态退出。 |
| **路径生效标记** | 确认测量实际执行了预期路径后输出 `engaged=1`，用 `--bench-must-match` 将其设为必需标记。 |

在仓库根目录初始化。下面的目标文件和脚本路径是示例。

```powershell
$autoresearchCli = '.agent/skills/autoresearch/scripts/autoresearch.py'
python $autoresearchCli init `
  --run-dir runs/operator-tuning `
  --target src/operator.py `
  --benchmark-cmd 'python tools/bench_operator.py' `
  --gate-cmd 'python tools/check_operator.py' `
  --bench-must-match 'engaged=1'
```

初始化后，在 `runs/operator-tuning/manual.md` 的 `[SETUP]` 填写目标、测量口径、预算和停止条件。例如，固定输入形状，耗时下降至少 10%，最多执行 8 轮候选实验。完成后运行 `baseline`。

[测量与门禁规则](../../.agent/skills/autoresearch/templates/manual.md#benchmark-and-correctness-gate) · [初始化命令](../../.agent/skills/autoresearch/SKILL.md#subcommands)

## 二、运行顺序和状态转移

```text
准备  init → 填写 manual.md 的 [SETUP] → baseline
循环  status → Agent 检查目标和预算
      ├─ 继续 → 选择候选并修改文件 → iterate → 更新实验笔记 → 回到 status
      └─ 停止 → 按第三节完成复盘和 finalize
```

`iterate` 产生并记录本轮的 `keep`、`discard` 或 `crash`。下一次 `status` 会把这些结果汇总显示。

1. **初始化。** 在 Git 仓库内选定运行目录，执行 `init`，指定 `--target`、`--benchmark-cmd` 和所需的正确性门禁、生效标记及指标提取规则。工具生成 `run.json`、`manual.md`、`ideas.md`、`learnings.md`、`experiment_log.md` 和 `results.tsv`。在 `[SETUP]` 填好目标、测量口径、预算和停止条件。
2. **建立基线。** 目标文件应处于干净状态。`baseline` 对当前 Git 提交运行已配置的门禁和 benchmark，通过后记为首个 `keep`。若基线失败，排查后再重测。启用了 `training_protocol` 时，候选实验要求已有通过的训练基线。
3. **在预算内迭代。** Agent 先看 `status` 中的最佳指标和 `retry_ready`，优先检查可重试候选。连续模式的经验整理安排在两轮实验之间，见第三节。
4. **结束运行。** 记录目标是否达成、剩余差距和停止原因。按第三节完成 RSI 审阅和 `finalize`，交付实验验收报告和独立的 `RSI_REPORT.html`。

[Skill 的实验循环](../../.agent/skills/autoresearch/SKILL.md#the-experiment-loop-agent-side) · [运行手册模板](../../.agent/skills/autoresearch/templates/manual.md#experiment-loop)

## 三、`rsi_mode` 与调用时机

在 `init` 时选择模式。`baseline` 和 `iterate` 结束后都会自动触发经验整理。

- **`acceptance`（默认）**。每轮自动收集凭据，随后直接查 `status` 并继续实验。审阅和应用经验集中到最后的 `finalize`。
- **`continuous`**。本轮结束后，根据生成的 `rsi/review-task.json` 更新 `rsi/review.json`。**审阅更新后、下一轮实验开始前，调用 `learn`** 验证并应用经验。

**收尾统一用 `finalize`。** 如果审阅还没完成，先运行 `finalize` 生成或刷新审阅任务，补齐 `rsi/review.json` 后再运行一次。

[RSI 经验整理协议](../../.agent/skills/autoresearch/references/experience-consolidation.md#policy) · [模式分支源码](../../.agent/scripts/rsi_learning.py#L487)
