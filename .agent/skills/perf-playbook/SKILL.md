---
name: perf-playbook
description: >
  HyperParallel 训练性能调优手册，涵盖瓶颈与优化技术的对应关系、融合算子和 CANN/PTA
  环境变量参考、算子级优化方法、利用率口径及验收目标（MFU、HFU、吞吐量）、
  优化器阶段开销核算，以及调优总结模板。性能分析定位瓶颈后，使用本 Skill 选择
  调优技术、设定 MFU 目标或汇总优化结果。本 Skill 提供参考资料和模板，分析明细
  由 profiling 和 memory-analysis Skill 生成。
---

# 训练性能调优手册

瓶颈明确后，选择针对性的技术，实施并记录改进过程。本 Skill 提供参考资料和报告模板。
`profiling` 将性能拆解为计算、通信、空闲和优化器耗时，`memory-analysis` 提供显存明细。
本手册帮助你根据这些结果选择技术并撰写总结。

**本文件是索引。** 按需阅读对应主题的参考文档。

## 使用时机

1. 先通过性能分析或显存分析明确瓶颈，再开始调优。
2. 在 `references/feature-scenarios.md` 中查找适用于该类瓶颈的技术。
3. 每次只应用一种技术，在同一节点上连续复测，保留经验证的改进。
4. 在调优总结 `templates/tuning-summary.md` 中记录每一步。

## 按瓶颈查阅参考资料

| 瓶颈或需求 | 参考资料 |
|---|---|
| 按场景选技术，包括固定路由、融合、重计算、卸载、重叠和并行布局 | [references/feature-scenarios.md](references/feature-scenarios.md) |
| 融合算子的可用选项、约束和适用场景 | [references/fused-ops.md](references/fused-ops.md) |
| 昇腾官方融合 API 快照、版本限制及训练适用性 | [references/ascend-fusion/index.md](references/ascend-fusion/index.md) |
| 影响性能的 CANN/PTA 环境变量 | [references/cann-pta-envs.md](references/cann-pta-envs.md) |
| 利用率口径、验收指标（MFU、HFU、吞吐量、单步时间）、目标设定及差距拆解 | [references/mfu-targets.md](references/mfu-targets.md) |
| 算子级优化方法，包括定位、多种计时口径和确认融合路径生效 | [references/fusion-methodology.md](references/fusion-methodology.md) |
| 优化器阶段开销，包括 Newton–Schulz FLOPs、MFU 未涵盖的实际计算量及相应优化方法 | [references/optimizer-overhead.md](references/optimizer-overhead.md) |
| 性能驱动的训练 RSI、按架构核查 FLOPs、限定范围的工作负载调优及分级门禁 | [references/training-rsi.md](references/training-rsi.md) |
| 优先优化框架、模块和重叠，再按模型情况深入分析 CUBE、HBM 和互连效率 | [references/hierarchical-performance-diagnosis.md](references/hierarchical-performance-diagnosis.md) |
| 运行故障、实质性性能缺陷、布局初始化及原始工作负载回归 | [references/failure-repair.md](references/failure-repair.md) |
| 验收复盘、证据资格、负面结果和可执行检查 | [references/acceptance-learning.md](references/acceptance-learning.md) |

## 脚本

`scripts/fetch_ascend_docs.py` 可获取官方 API 正文并记录 URL、版本和哈希，也可用
`--query "rmsnorm rsqrt"` 搜索本地融合算子目录。脚本会拒绝安全验证页和错误页。
训练兼容性和反向支持仍需在当前运行环境中验证。[mfu-riser](../mfu-riser/SKILL.md)
负责有预算限制的训练实验，并在采集实际算子证据后查阅本知识库。

`scripts/extra_flops.py` 将已执行但不计入模型 FLOPs 的工作量（Newton–Schulz、
路由修正、选择性重计算及通过性能分析测得的额外计算量）汇总到
`hfu_extra_tflops_per_step`，并生成逐项推导供调优总结使用。每项都必须声明来源。
参见 [references/optimizer-overhead.md](references/optimizer-overhead.md) 第 3 节。

<a id="evidence-provenance"></a>
## 证据来源

每份参考资料都会标明证据来源，便于评估其适用性。

| 标签 | 含义 | 使用方式 |
|---|---|---|
| 先验知识 | 通用工程实践或已发表的算法，尚无本仓库的测量数据 | 用作指导。实测结果与之不一致时，优先采用实测结果并更新参考资料。 |
| 实测案例 | 本仓库已记录的优化实验结论，附实验台账位置 | 引用其核算口径和实测规模。外推到其他配置前重新验证。 |
| 混合 | 由实测案例校准的先验知识 | 依据文中标注区分先验知识与实测结论。 |

根据测量结果修订先验知识。将差异记入缺口清单，更新参考资料，并将其标记为混合或实测案例。
验收目标应根据当前配置设定，例如在另一套配置中提出的「MFU 应超过 40%」不能直接用作
当前验收标准。参见 [references/mfu-targets.md](references/mfu-targets.md) 第 3 节。

## 报告模板

`templates/tuning-summary.md` 用于记录每项尝试的技术、目标瓶颈、前后明细和保留或回退决策。
报告包含最终最佳配置的性能拆解和优化轨迹图。每轮实验一行，按时间从早到晚排列。

## 强制规则

- **先做拆解。** 通过性能分析或显存分析明确目标瓶颈后，才实施优化。
- **每次只用一种技术，在同一节点上连续复测。** 跨时段或跨资源池的 A/B 对比无效，
  此规则与 `autoresearch` 一致。
- **证据可复现。** 每个优化前后的指标均附命令、提交和环境。仅保留实测有收益的技术。
- **检查优化机制。** 声称有提速前，用目标瓶颈占单步时间的比例核实提速幅度是否可实现。
  超出机制能够解释的收益时，检查测量误差。
- 性能分析数据由 `profiling` 采集，显存快照由 `memory-analysis` 采集。本 Skill 用于选择和记录技术。
