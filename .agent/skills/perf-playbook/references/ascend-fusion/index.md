# 昇腾融合算子知识索引

> **证据来源**　官方文档与接入约束。当前训练环境的性能收益需要实测验证。

2026-11-04 从 `Pytorch/700` 分支获取了 8 个面向 `PyTorch2.5.1` 的官方文档页面。
文档内容可能变化，与 torch_npu 2.9 或 CANN 9.0 的兼容性仍待验证。仓库提供[可搜索条目](catalog.json)。
按需获取时记录请求 URL、最终 URL、获取时间和内容哈希。

| 接口 | 官方文档 | 训练接入要求 |
|---|---|---|
| `torch_npu.npu_fusion_attention` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000156.html) | 文档仅面向训练。验证掩码、缩放、dropout、布局、变长序列及反向。训练使用训练版 FlashAttention。 |
| `torch_npu.npu_rms_norm` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000139.html) | 保留 epsilon、归一化维度和 gamma 的数据类型。文档列出了反向中间量，仍需独立验证实际 autograd 行为。 |
| `torch_npu.npu_swiglu` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000143.html) | 所选维度必须能被 2 整除，输入必须连续且非空。验证 gate/up 顺序及反向。 |
| `torch_npu.npu_rotary_mul` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000141.html) | 验证分半或交错布局及 cos/sin 梯度。文档指出训练可能保留输入，从而增加显存。 |
| `torch_npu.npu_grouped_matmul` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000160.html) | 此版本文档明确限制为仅推理。训练接入需要与环境匹配的训练和反向实现，并进行独立验证。 |
| `torch_npu.npu_moe_init_routing` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000169.html) | 此版本只描述推理，autograd 支持仍待验证。验证置换、token 守恒及梯度。 |
| `torch_npu.npu_moe_finalize_routing` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000167.html) | 此版本只描述推理。用于训练时，需单独实现并验证反向，保留缩放权重及路由索引语义。 |
| `torch_npu.optim.NpuFusedAdamW` | [参考文档](https://www.hiascend.com/document/detail/zh/Pytorch/700/apiref/apilist/ptaoplist_000298.html) | 仅适用于 AdamW 参数组。Muon 参数继续使用 Muon。验证优化器状态、偏差校正、解耦权重衰减、epsilon 和逐步参数更新。 |

**仅推理是兼容性限制。** grouped matmul 和两个 MoE 路由接口即使支持 BF16 或列出了训练系列设备，
仍需验证训练支持。如果新版本提供训练路径，或框架提供自定义反向，记录实现来源，并分别验证所有输入和参数的梯度。

## 获取与更新

```bash
python .agent/skills/perf-playbook/scripts/fetch_ascend_docs.py --query "rmsnorm rsqrt"
python .agent/skills/perf-playbook/scripts/fetch_ascend_docs.py --out /path/to/doc-cache
```

关键词搜索返回候选条目。阅读相应文档，并与实际形状、数据类型、设备和版本匹配。
仅刷新目录中明确列出的官方链接。登记新版本前，先在官方索引中找到正文 URL。
即使返回 HTTP 200，WAF、安全登录页和错误页也视为无效。刷新失败时保留已有清单。

下载器保留页面中可读的文本。遇到公式图片和图示时查阅官方原页面。

## 从 API 到经过验证的优化

1. 确定运行时热点、形状、数据类型、步幅和源码调用点。
2. 检查文档中的版本、设备和训练限制，再检查已安装的接口及反向支持。
3. 针对实际形状分布，运行前向和反向对比、回退检查及微基准。
4. 在训练进程中记录融合路径的调用次数和受支持形状的覆盖范围，并用追踪结果核实。
5. 禁用 profiler，按固定的模型 MFU 口径测量完整训练步的端到端收益。

参见[融合方法](../fusion-methodology.md)。保留历史案例的完整证据和适用限制。
已验收的案例可加到本节或对应模型的文件中。保留负面结果，将尚未核实的解释标为假设。

## 已验收的训练案例

- [Qwen3 MoE + Muon：Q/K RMSNorm 融合和两项负面结果](../cases/qwen3-muon-qk-rms-20261105.md)。
  加载 30B 模型权重，使用 4 个节点、32 个 die、原生路由和 16 层重计算。
  Q/K 归一化融合提升完整训练步吞吐约 2.9%。Muon 布局和 foreach 变更以及因果 FlashAttention
  模式均实际生效，但各自收益都低于 2% 的保留门槛。用户为本次短跑批准了 5% 的数值容差。
  长期收敛及其他模型或软件版本上的收益需要另行验证。
