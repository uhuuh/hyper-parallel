# Qwen3 MoE + Muon：Q/K RMSNorm 融合和两项负面结果

> **证据来源**　训练实验。结果适用于实测配置。模型吞吐的提速需要独立于算子提速进行测量。

## 配置和测量协议

加载 Qwen3-30B-A3B 权重，使用 4 个节点、32 个 die，HSDP 为 shard8/replica4，
TP/CP/EP/PP 均为 1。全局批量为 32，微批量为 1，使用 BF16 和原生路由，前 16 层执行重计算。
Muon 采用 5 次 asym5 Newton–Schulz 迭代，并包含 AdamW 路径。
环境版本是 CANN 9.0.0、Torch 2.9.0、torch_npu 2.9.0.post2 和 Transformers 5.20.0。
每次运行完成 50 步，主测量窗口为第 11–50 步，辅助窗口为第 31–50 步。
声明的峰值为 376 TFLOPS/die，采用完整 S×S PaLM 口径。
基准运行禁用 profiler，另做一次 50 步独立运行，对 rank 0、8、16、24 的第 11–13 步采集性能数据。

MFU 分子只计有效模型工作量。本案例的 HFU 计入 16 层重计算，未涵盖 Muon/AdamW。
用户批准的验收标准为模块相对 RMS 误差 ≤5%、归一化最大误差 ≤5%，整模型标量 rtol 5% / atol 0.01。
这些标准适用于本次短跑，长期收敛须另行验收。性能保留阈值单独设为 2%。

## 已验证的改进

模型主干已使用融合 RMSNorm、FlashAttention、RoPE、grouped matmul 和 SwiGLU，
而 GQAAttention 仍使用 HF Q/K RMSNorm。追踪显示形状 [1,S,32,128] 和 [1,S,4,128] 上
执行了 FP32 Pow/Mul/Reduce/Cast 链。将 128 维归一化调用替换为 `npu_rms_norm`
及其运行时反向，保留 gamma 的身份、epsilon、BF16 和非连续输入布局。
用 `wraps` 保留原前向接口。

- 基线 `000-a8e78934` 的 MFU 为 13.5283%，吞吐为 59,078.37 tokens/s，单步耗时为 2.132071 s。
- Q/K 融合 `003-ef80585b` 的 MFU 为 13.9239%，吞吐为 60,805.91 tokens/s，单步耗时为 2.071497 s，相对提升 2.92%。
- 峰值已分配显存从 43.0972 降至 40.7218 GiB/die。
- rank 0 的 3 个采集步中，Q/K 形状的 5664 次标量算子链调用变为 384 次 RmsNorm 和 288 次 RmsNormGrad。
  设备内核耗时总和从约 323 ms 降至 53 ms。关键路径占比需按跨流依赖另行计算。
- 使用实际步幅和非单位 gamma，在长度 3776、3777、4096 上进行前向和反向探测。
  Q 提速约 5.6–5.7×，K 提速约 1.9–2.0×，端到端收益更小。
- 1600 个 rank-step 的输入均一致。与基线相比，loss 最大相对差为 0.38%，梯度范数最大相对差为 3.01%，均在批准的阈值内。
- 独立确认 `006-dd4473f5` 通过，MFU 为 13.9232%，吞吐为 60,802.86 tokens/s，
  相较第一次 Q/K 结果约为 -0.005%。1600 个 rank-step 的输入、loss 和梯度逐位一致。
  用完 6 次候选和确认实验预算后停止，未达到 20% 的 MFU 目标。

## 已验证的负面结果

1. `004-8a261598` 保留 Q/K 融合，将转置后的 Muon 输入转为连续布局，并用 foreach 合批处理
   两个独立系数的缩放。Newton–Schulz 系数、迭代次数、BF16 和矩阵乘法次数均保持原样。
   整模型输入、loss 和梯度与 Q/K 父版本逐位一致。追踪显示减少了部分 Transpose/Muls，
   占主要开销的 BatchMatMul 基本不变。MFU 为 13.9527%，相对父版本仅提升 0.21%，因此弃用。
2. `005-cae21f04` 先逐元素验证纯因果掩码，再用 FlashAttention 的 `sparse_mode2` 和压缩因果掩码。
   padding 和非纯因果掩码使用原实现。预检查涵盖 Q/K/V 梯度及 padding。路径生效 102400 次，
   整模型标量逐位一致。MFU 为 13.9884%，相对父版本仅提升 0.46%，因此弃用。
   原实现设置了 `next_tockens=0`，在切换模式前已使用因果稀疏计算。

## 适用范围和证据

官方 700 分支的 RMSNorm 和 FlashAttention 页面提供语义参考。与 2.9 运行时的兼容性需要独立验证。
检查已安装的训练计算图和反向注册，再在当前设备上测量前向和反向。
仅推理的 API 需要有单独验证的训练实现才能用于替换训练算子。

基线与候选在不同日期运行，环境变化也可能解释小幅收益，因此需要独立确认。长期收敛需要超过 50 步的专门验收。

- `REPORT.md` 和 `all_trials.csv` 记录所有结果、失败、中断和确认运行。
- `profile_comparison_000-a8e78934_to_003-ef80585b.json` 提供 4 个 rank 的优化前后算子证据。
- `planning/qk_microbenchmark.json` 提供独立的同步微基准及数值对比。
- `planning/ns_kernel_comparison.json` 和 `planning/attention_kernel_comparison.json` 解释负面结果的机制。
- `loop/trials/*/source.tar.gz` 和 `context.json` 提供完整源码哈希与配置。
- `communication_compute_timeline.html` 展示设备计算、通信及空闲区间。PP1 的空闲区间按设备空闲解读。

先确定哪些归一化路径仍未融合。即使已有 FlashAttention 或 GMM 接入，也应按子路径核查融合情况。
算子路径生效、局部提速及端到端收益都需各自的证据。
