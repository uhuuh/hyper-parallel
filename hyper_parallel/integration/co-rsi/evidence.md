# 适配器与证据

Co-RSI 在候选快照执行 `adapter.py`。适配器从 stdin 读取 `snapshot_id` 和 `public_input`（含 `task`、`split`、`evidence_root`、`alignment` 和 `plan`），使用候选源码与指定训练依赖运行。每次在 `evidence_root/<request_id>/` 写 `request.json` 和 `evidence.json`，stdout 仅返回 `{"request_id":"..."}`。证据须含 split、request_id、snapshot_id、workload（gbs/mbs/seq）、world_size、engaged、逐 rank 完成状态及每步微批哈希，并以 `artifacts=[{path,sha256}]` 登记请求、日志、原始记录和报告。固定初始权重、优化器、输入、掩码和标签，参考与候选均禁用 eager。缺失证据标记 BLOCKED。

## 精度对齐

精度准备直接调用 Codex。按 HF 模型嵌入技能执行 S0–S3，归档迁移规格、released-layout pin、单节点原生 HF bitwise parity 和 smoke loss，以及分布式等价矩阵。使用 `hf_mfu_artifacts/stages.json` 登记各阶段的状态和证据路径，控制器校验交付后再启动性能 Run。

## 性能评测

| Split | 运行与归档 |
|---|---|
| Train | warmup 后采集至少两步实际 profile。提交各 rank 的 `profiled_steps`、`profile_artifacts` 和不超过 64 KiB 的 `profile_summary`，覆盖热点、形状、dtype、调用位置、最慢 rank、关键路径、通信、空闲及 Host 开销，缺失项标为 unknown。 |
| Val | 单次三步，首步比较精度，第 2、3 步计时，不启用 profiler。 |
| Test | 从相同初始状态独立跑 `final_steps`，每步比较精度并计时，禁用 profiler。至少 10 步，完整 mfu-riser 验收至少 20 步。 |

Val/Test 按精度技能与计划容差检查 loss、裁剪前 FP32 global grad norm、初始状态、学习率及输入哈希。归档判定器输出的 `precision/<split>.json`，状态须为 PASS。提交 `profiler_during_timing=false`、`timed_steps` 和各步最慢 rank 的 `step_seconds`。计时覆盖完整更新、优化器和同步，精度比较及日志导出在计时外，并归档逐 rank 原始计时。

`independent_work` 记录 `convention="causal_useful_training"`、`global_model_flops`、`global_model_tokens`、`derivation` 和 `derived_from_reported_mfu=false`。按实际架构及因果键计算每步固定有效工作量，排除 padding、重计算和额外优化器工作。工作量不固定则 BLOCKED。峰值使用实际设备、dtype 和 dense/per-die 口径，计划须附来源及估算限制。宿主用最慢 rank 步耗时的均值算 MFU。
