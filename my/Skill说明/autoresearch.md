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

本节中的文件都是**当前运行目录内的文件**。以 `--run-dir runs/operator-tuning` 为例，执行过程中会使用下面 6 种固定路径的 Markdown。它们并非全部由 `init` 创建，也不全部由程序填写。

### 2.1 各份 Markdown 何时生成、由谁更新

以下路径均相对 `runs/operator-tuning/`。

| 文件 | 何时生成 | 谁在何处修改 | 何时读取、用途 |
| --- | --- | --- | --- |
| `manual.md` | `init` 从模板复制，文件已存在时不覆盖。 | Agent 在运行目录的副本中填写 `[SETUP]`，记录目标、测量口径、预算、停止条件等。 | 开始实验及执行各轮实验时遵循，约束可修改文件、可读范围、门禁和操作规则。 |
| `ideas.md` | `init` 从模板复制，文件已存在时不覆盖。 | 实验负责人或 Agent 初始化想法；每轮后由 Agent 更新候选及探索状态。 | 每轮选择下一项实验前读取；使用 `[ ]`、`[~]`、`[x]` 区分尚未、部分和已完成探索。 |
| `learnings.md` | `init` 从模板复制，文件已存在时不覆盖。 | Agent 在运行目录中维护跨实验结论，出现意外正面或负面结果后更新。 | 每轮开始读取，指导后续实验；保存可行动的结论，不代替单次实验流水账。 |
| `experiment_log.md` | `init` 从模板复制，文件已存在时不覆盖。 | 每次 `iterate` 返回后，由 Agent 追加想法、改动、路径生效、门禁、结果、分析和重试条件；停止时补充目标差距与原因。 | 每轮开始重读，避免重复失败路线；已有条目不改写。 |
| `rsi/REVIEW_REQUIRED.md` | 共享 RSI 工具执行 `inspect` 时生成或刷新；不是 `init` 的模板副本。 | 程序根据当前运行生成任务说明。Agent 按说明编写的是 `rsi/review.json`，不是修改这份任务说明。 | 进入经验审阅时读取，要求覆盖全部实验并检查已有经验。 |
| `RSI_REPORT.md` | 共享 RSI 工具每次输出处理结果时生成或刷新，包括排队、待审阅、阻塞和完成状态。 | 程序根据审阅、验证及应用结果写入，不由 Agent 手工填写。 | 查看当前经验沉淀状态；交付时核对最终是否完整，同时提供 HTML 报告。 |

`rsi/REVIEW_REQUIRED.md` 的生成时机受第三节的模式影响：`continuous` 会在实验后的经验处理边界执行 `inspect`；默认 `acceptance` 在普通迭代边界只排队，到 `finalize` 时才执行完整审阅流程。因此，不能把运行目录中已经出现 `RSI_REPORT.md` 当作复盘完成，报告可能仍是 `QUEUED` 或 `REVIEW_REQUIRED`。

另外，Skill 要求交付**实验验收报告**，但没有为它规定统一的 Markdown 文件名或自动生成入口；由 Agent 汇总实际结果并交付。已验证经验也可能新增或更新所属 Skill 的 Markdown，那是仓库经验资产，不属于上表这 6 种固定路径文件。

### 2.2 按实际读写顺序运行

```text
init
  ├─ 创建 run.json 和 results.tsv，初始化 RSI 配置
  └─ 将 4 份模板复制到 --run-dir（已有副本不覆盖）
      manual.md / ideas.md / learnings.md / experiment_log.md
    ↓
Agent 填写 manual.md 的 [SETUP]，准备 ideas.md 中的初始想法
    ↓
baseline
  ├─ 对当前提交执行门禁和性能测量，成功后记录首个 keep
  └─ 调用 RSI 工具，生成当前状态的 RSI_REPORT.md
    ↓
status → Agent 检查目标、预算和 retry_ready
  ├─ 继续
  │   → Agent 遵循 manual.md，读取 ideas.md、learnings.md、experiment_log.md
  │   → 选择候选，修改声明的目标文件，保持未提交
  │   → iterate
  │       ├─ 提交候选 → 门禁 → benchmark → keep / discard / crash
  │       ├─ 自动追加 results.tsv、candidates.jsonl
  │       ├─ 非 keep 时，用新提交恢复实验前的目标文件
  │       └─ 按 rsi_mode 调用经验处理，刷新 RSI_REPORT.md
  │   → Agent 追加 experiment_log.md，更新 ideas.md、learnings.md
  │   → 连续模式下，按审阅任务补齐 review.json 并调用 learn
  │   → 回到 status
  │
  └─ 停止
      → Agent 记录目标是否达成、剩余差距和停止原因
      → finalize：触发最终经验处理；缺少审阅时生成任务并要求补齐
      → 需要审阅时，Agent 读取任务并完成 rsi/review.json，再运行 finalize
      → 检查完整覆盖、证据和回归，刷新最终 RSI 报告
      → 交付实验验收报告及 RSI 报告
```

`iterate` 自动生成的是指标、提交和决策凭据；**“更新实验笔记”由 Agent 执行**。程序将 `experiment_log.md`、`ideas.md` 和 `learnings.md` 列入记录提交范围，不代表它会自动生成这些文件中的分析内容。运行时应修改 `--run-dir` 下的副本，不回写 `.agent/skills/autoresearch/templates/`。

### 2.3 状态与代码依据

`keep`、`discard`、`crash` 是实验决策；`QUEUED`、`REVIEW_REQUIRED`、`BLOCKED`、`COMPLETE` 是经验沉淀状态。两者独立。下一次 `status` 汇总实验记录；RSI 报告说明经验处理状态。基线失败时应排查并重测；启用了 `training_protocol` 时，候选实验要求已有通过的训练基线。

| 依据 | 实际行为 |
| --- | --- |
| [autoresearch.py：command_init()](../../.agent/skills/autoresearch/scripts/autoresearch.py) | 将 4 份 Markdown 模板复制到运行目录，仅在目标文件不存在时复制。 |
| [SKILL.md：Agent 侧实验循环第 1、4 步](../../.agent/skills/autoresearch/SKILL.md#the-experiment-loop-agent-side) | 要求 Agent 每轮读取笔记，并在实验后追加日志、更新想法和经验。 |
| [loop.py：iterate()、_bookkeeping_paths()](../../.agent/skills/autoresearch/scripts/loop.py) | 写入实验凭据，管理候选保留与恢复，并将运行笔记纳入记录提交范围。 |
| [rsi_learning.py：inspect()、_report()、synchronize()](../../.agent/scripts/rsi_learning.py) | 生成审阅任务说明，输出或刷新 RSI 报告，并按模式决定排队或执行审阅。 |

[运行手册模板](../../.agent/skills/autoresearch/templates/manual.md#experiment-loop) · [实验日志条目模板](../../.agent/skills/autoresearch/templates/experiment_log.md)

## 三、rsi_mode：经验沉淀时机

`rsi_mode` 决定何时审阅本轮经验，并将合格结论沉淀到可复用的 Agent 资产中，不改变正确性门禁、性能测量和 `keep/discard/crash` 规则。

| 模式 | 处理时机 |
| --- | --- |
| `acceptance`（默认） | 每轮只记录和排队，最终执行 `finalize` 时统一审阅并应用改进。 |
| `continuous` | 已完成实验之间，清理结束后及时审阅；补齐审阅后通过 `learn` 应用改进，最后仍需 `finalize`。 |

初始化时用 `--rsi-mode` 选择，运行中不能切换。

**经验整理不等于新建 Skill。** 它判断本轮经验是否值得沉淀，以及应如何复用或改进已有资产：

- `new`：新增已验证、可推广的经验，通常写入所属 Skill 的参考文档；不表示新建一个 Skill。
- `update`：原位改进已有 Skill 文档或工具脚本。
- `reuse`：已有相同经验，直接引用，不重复创建。
- `defer` / `reject`：证据不足则暂缓；仅适用于本地、重复或无法复用的发现不写入通用资产，保留处理理由。

```text
运行目录的 learnings.md：积累本轮经验
    → Agent 编写 rsi/review.json：分类、证据和修改方案
    → learn / finalize：工具检查证据、应用修改并执行回归
    → RSI_REPORT.md / HTML：报告实际处理结果
```

新增流程类经验通常位于 `.agent/skills/<所属Skill>/references/experience/<经验ID>.md`；已有规则直接更新原文件。索引记录在 `.agent/learning/registry.json`。Agent 负责判断和编写方案，共享工具不自行生成经验；缺少审阅时返回 `REVIEW_REQUIRED`。

交付前运行：

```powershell
python $autoresearchCli finalize --run-dir runs/operator-tuning
```

即使没有新经验，也需完成复盘并交付 RSI 报告。`finalize` 检查经验沉淀，不替代实验验收；经验更新会形成独立本地提交，不自动推送或发布。

[经验沉淀协议](../../.agent/skills/autoresearch/references/experience-consolidation.md#policy) · [归档规则](../../.agent/skills/autoresearch/references/experience-consolidation.md#routing-into-the-current-architecture) · [共享实现](../../.agent/scripts/rsi_learning.py)
