# MFU Riser 使用说明

MFU Riser 在固定工作负载和预算内迭代优化训练 MFU。Agent 根据实测证据设计候选、实现改动并决定下一轮做什么。Linux 上的 Python 控制器负责执行单轮实验、验证证据、记录历史和返回下一步状态。

## 一、正常流程

1. 准备先验和运行配置
   - 使用 parallel-strategy-analyzer 估算可行并行布局、显存和成本，整理为 prior.json。已有稳定布局可以直接作为基线。
   - 准备可复现的初始状态、数据、设备和训练入口。将项目启动器与验证器接入 run.json 的 commands，配置 precheck、benchmark、profile、validate、cleanup 五个阶段。
   - 用 `init --config <run.json> --run-dir <新实验目录>` 初始化。控制器保存冻结的 config.json，记录验证器哈希和预算。run.json 是调用者提供的文件，路径由 --config 指定。

2. 建立基线
   - 初始化后查询 status。收到 baseline 时运行基线实验，结束后再次查询 status。

3. 按状态迭代
   - 重复「查询 status → 按 next_action 执行 → 再查 status」。根据返回值规划候选、开启验收序列或进入确认。具体操作见 2.1。

4. 确认与交付
   - 验收序列达标后，Agent 提交 kind=confirm，独立复测当前 best 的相同源码和工作负载。两次 MFU 都达标，且相对偏差在 noise_fraction 内，才设置 target_confirmed。偏差超限的复测记为 unstable。
   - 目标确认或预算耗尽后完成 RSI 复盘。Agent 根据 rsi/review-task.json 编写 rsi/review.json，执行 finalize 完成复盘，再用 report 输出实验报告。
   - 墙钟预算从 init 开始，包含规划时间。候选、确认和失败实验都占用次数预算，另有一个基线名额。预算用尽时，交付已验证的最佳结果及其工作区、配置和源码快照。

## 二、`status.next_action` 的状态转移

### 2.1 状态与分支

![MFU Riser 状态转移图，包含筛选、验收、独立确认和停止分支](./mfu-riser-status.png)

先看 status.next_action，再执行对应操作。

- `baseline`
  准备 plan.json，设置 kind=baseline、parent=null、actions=[]，并声明 workspace 和 source_paths。运行 `trial --plan <plan.json>`。首个验证通过的基线同时成为 baseline 和 best。
- `plan_from_critical_path`
  先用 status 返回的 target_step_budget_seconds 和 required_step_savings_seconds 量化差距，再调查关键路径上未被掩盖的耗时，据此提出候选。
- `plan_from_best_profiling`
  根据当前 best 的 profiling 证据和历史失败结果提出候选。
- `start_acceptance_series`
  按 2.2 创建关联验收序列，在新目录查询 status，从 baseline 开始复跑筛选胜出的源码。
- `confirm_best`
  提交 kind=confirm 的计划，parent 指向当前 best，用相同源码和工作负载独立复测。复测结束后重新查询 status。
- `finalize_learning`
  按 RSI 审阅要求完成复盘，执行 finalize 后重新查询 status。
- `stop`
  查看 stop_reason。若为 pending_trial_requires_recovery，执行 recover，清理后再查 status。目标已确认或预算已耗尽且复盘完成时，结束本序列。

status 按以下优先顺序选择下一步。

```text
有 pending → stop，等待 recover
target_confirmed、time_budget_exhausted 或 trial_budget_exhausted → 复盘未完成时返回 finalize_learning，否则返回 stop
没有有效 best → baseline
best 达标 → screening 返回 start_acceptance_series，acceptance 返回 confirm_best
best 未达标且低于 low_mfu_threshold_percent → plan_from_critical_path
其余未达标情况 → plan_from_best_profiling
```

低 MFU 阈值由 run.json 的 performance_policy.low_mfu_threshold_percent 设置。设为 10 时，当前 best 尚未达到目标且 MFU 严格低于 10%，才返回 plan_from_critical_path。刚好 10% 且仍未达标时，返回 plan_from_best_profiling。未配置该字段时按 0 比较，正常情况下不会进入关键路径分支。

实验失败时，完成清理后重新查询 status，由控制器决定下一步。

两个规划分支共用同一种候选执行方式。Agent 在隔离工作区实现候选，或通过功能开关启用候选，再用 kind=candidate、parent=当前 best 的 plan.json 执行 trial。有效候选的相对 MFU 提升超过 noise_fraction 时，记为 keep 并更新 best。有效但收益不足时记为 discard。实验结束后重新查询 status。

baseline、candidate 和 confirm 都通过 trial 执行。控制器先保存源码快照并写入 pending，然后运行以下阶段。

```text
precheck  检查资源、兼容性、数值及回退行为。
benchmark 关闭 profiler，运行完整训练步并采集端到端耗时。
profile   用同一源码和配置单独采集性能数据，预热后至少采集两步。
validate  检查原始证据并写出 measurement.json。控制器再核验源码、各 rank、测量窗口、工作量和门禁，计算 MFU。
cleanup   清理本轮作业。
```

### 2.2 短序列与长序列如何配置

默认直接进入 acceptance。控制器要求测量至少 20 个稳态训练步。要先跑短序列，编辑 init --config 指定的 JSON 文件，将下面的字段合并到现有 run.json。

```text
performance_policy.validation_level = "screening"
performance_policy.flops_accounting.method = "architecture_aware"
workload.model_config_sha256 = 实际模型配置的 64 位十六进制 SHA-256
workload.train_steps = 12
workload.window = [5, 12]
```

12 和 [5, 12] 是示例。适配器实际执行 12 步，第 5 到第 12 步共 8 步计入 MFU。筛选阶段的验证器仍需提交模型语义、实现正确性和候选路径生效证据。候选路径门禁按改动类型适用。

筛选达标得到 start_acceptance_series 后，复制配置，将 validation_level 改为 acceptance，按需要调整 train_steps 和 window。用 `init --config <验收配置> --run-dir <新验收目录> --parent-run <筛选目录>` 创建关联序列。除测量窗口和训练步数之外，保持 workload 及 FLOPs 核算口径一致。新验收序列的首轮 baseline 复跑筛选胜出的源码并继承其候选动作。这个复跑达标后进入 confirm_best，否则在验收序列里继续优化。

### 2.3 Agent 如何规划优化实验

1. **量化目标差距。** 两个规划状态都以当前 `best` 的性能分析数据为主要依据，最近失败或被丢弃的实验可作为补充证据。`plan_from_critical_path` 优先用 `target_step_budget_seconds` 和 `required_step_savings_seconds` 计算每步还需节省多少时间，再找最慢 rank 上未被重叠掩盖的开销。`plan_from_best_profiling` 从当前最佳实验的热点出发选择下一项优化，也可以结合关键路径判断收益。
2. **比较少量候选，选出本轮要验证的假设。** Agent 将热点定位到实际算子、形状和源码调用点，检查 dtype、布局、反向支持和数值语义。候选可按「预计完整训练步节省时间 × 证据可信度 ÷ 实现与验证成本」粗略排序。比如目标要求每步省 143 ms，而关键路径上可消除的通信只有 80 ms，就继续调查计算或重计算。只有一个有依据的候选时可直接验证，收益或兼容性不明确时可先做小规模探测。
3. **写入 `plan.json`，执行一轮实验。** 设置 `kind=candidate` 和 `parent=当前 best`，在 `observation`、`evidence` 和 `knowledge` 中记录观察与依据，用 `mechanism` 和 `actions` 说明改动，并用 `expected_effect`、`falsifier` 和 `compatibility` 写清预期收益、推翻假设的条件和适用约束。一次 `trial --plan <plan.json>` 执行一轮实验，独立运行的 benchmark 和 profile 都归入这一轮。一份方案可以包含多项相互依赖的改动，这一轮测得的是组合收益。要量化某项改动的贡献，需要另开实验做消融。
4. **按结果规划下一轮。** 先确认新路径实际生效、数值验证通过，再比较无 profiler 的完整训练步 MFU。有效候选的相对收益超过 `noise_fraction` 时，控制器更新 `best`。Agent 再查 `status`，结合更新后的 `best` 和本轮结果重新排序。下一轮候选和最终的 `kind=confirm` 各自提交计划并单独调用 `trial`。

[规划规则](../../.agent/skills/mfu-riser/references/planner.md) · [方案字段与示例](../../.agent/skills/mfu-riser/references/contracts.md#planjson)

### 2.4 perf-playbook 的读取与写回

[perf-playbook](../../.agent/skills/perf-playbook/SKILL.md) 是训练性能调优手册。它帮助 Agent 把实测瓶颈变成可验证的候选。例如，计算热点由一串小算子组成时，可以评估算子融合，并核查实际形状、dtype、反向支持和回退条件。通信等待占据关键路径时，可以尝试计算与通信重叠，并检查额外缓冲区的显存开销。若峰值来自激活，可评估选择性重计算或卸载。若慢步卡在取批，则先测等待时间，再比较数据加载进程数和预取深度。优化器更新慢时，先区分更新计算、状态传输和同步各占多少时间。

手册还统一 MFU、HFU 和吞吐量的核算口径。用路径生效标记和数值检查确认改动确实被执行且结果正确，再在相同工作负载下测完整训练步，判断收益是否超过噪声。实测案例会同时给出改动、收益和适用范围。调优总结模板用于记录每轮实验的命令、提交、环境、前后指标和保留或回退决定。

- **准备实验时读取。** 直接查 [训练 RSI 协议](../../.agent/skills/perf-playbook/references/training-rsi.md)，固定目标、模型语义、路由、测量口径和验收标准。
- **规划候选时读取。** 在 `plan_from_critical_path` 或 `plan_from_best_profiling`，Agent 依据当前 `best` 的实测证据选择优化手段。需要按瓶颈找方法时打开总入口；已有明确问题时，可直接查 [分层性能诊断](../../.agent/skills/perf-playbook/references/hierarchical-performance-diagnosis.md) 或 [昇腾算子索引](../../.agent/skills/perf-playbook/references/ascend-fusion/index.md)。将本轮采用的参考资料路径写入 `plan.json` 的 `knowledge` 字段。
- **遇到故障时读取。** 出现运行故障或重大性能缺陷时，直接查 [故障修复流程](../../.agent/skills/perf-playbook/references/failure-repair.md)。修复后在原始工作负载上重跑，保留回归证据。
- **复盘时写回。** Agent 将经过审阅、证据充分且可推广的发现写入手册案例，或更新已有参考资料。记录触发症状、运行时版本和形状、源码哈希、改动、数值验证与路径生效证据、完整训练步收益和适用范围。未验证的解释留作假设，所有实验结果留在历史中。默认在验收收尾时沉淀；`rsi_mode=continuous` 时可在单轮实验清理完成后复盘。

## 常用命令

从 Linux 上的 hyper-parallel 仓库根目录运行。plan.json 按 status 建议选择 baseline、candidate 或 confirm。

```bash
python .agent/skills/mfu-riser/scripts/mfu_riser.py init --run-dir <run-dir> --config <run.json>
python .agent/skills/mfu-riser/scripts/mfu_riser.py status --run-dir <run-dir>
python .agent/skills/mfu-riser/scripts/mfu_riser.py trial --run-dir <run-dir> --plan <plan.json>
python .agent/skills/mfu-riser/scripts/mfu_riser.py recover --run-dir <run-dir>
python .agent/skills/mfu-riser/scripts/mfu_riser.py finalize --run-dir <run-dir>
python .agent/skills/mfu-riser/scripts/mfu_riser.py report --run-dir <run-dir>
```

## 源码索引

- .agent/skills/mfu-riser/SKILL.md
- .agent/skills/mfu-riser/references/{contracts,acceptance,planner}.md
- .agent/skills/mfu-riser/scripts/mfu_riser.py 中的 initialize、run_trial、recover、status、report
- .agent/skills/mfu-riser/scripts/riser_contract.py 中的 validate_config、series_transition、validate_measurement、decide
