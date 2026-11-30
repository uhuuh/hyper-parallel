# 优化器与模型之外的计算开销

> **证据来源**　混合。包含通用工程实践、已发表的 Newton–Schulz 算法，以及本仓库一次 MoE 预训练的利用率核查。
> 参见[证据来源](../SKILL.md#evidence-provenance)。

MFU 分子只统计模型计算，参见 [mfu-targets.md](mfu-targets.md) 第 1 节。
优化器迭代、路由修正和选择性重计算都属于**分子以外实际执行的工作**。
省略这些工作可能低估设备利用程度，将优化引向错误的瓶颈，也可能掩盖降低优化器开销的机会。

本文给出相关核算口径、可用脚本估算的方法，以及决定是否优化和如何优化的标准。

## 1. 先测阶段占比，再看绝对成本

先用 `profiling` Skill 得到计算、暴露通信、设备空闲和优化器的拆解，确定优化器占单步时间的比例。

| 优化器占单步时间 | 解读 |
|---|---|
| < 5% | 记录这项成本，优先处理其他更大的瓶颈。 |
| 5%–15% | 计入 HFU 分子。其优化空间有限，优先处理开销更大的计算或通信。 |
| > 15% | 主要瓶颈。采用第 4 节方法，并将其工作量计入 HFU，以正确解读 MFU。 |

## 2. 推导 Newton–Schulz FLOPs

Muon 使用 Newton–Schulz 迭代正交化梯度矩阵。形状为 m×n 的矩阵 `X` 必要时先转置以保证 m ≤ n。
参考实现每次迭代执行三次矩阵乘法。

| 操作 | 形状 | FLOPs |
|---|---|---|
| `A = X Xᵀ` | (m,n)×(n,m) | 2·m²·n |
| `A A` | (m,m)×(m,m) | 2·m³ |
| `B X` | (m,m)×(m,n) | 2·m²·n |

**每个矩阵、每个优化器步**的成本为 `ns_flops = steps × (4·m²·n + 2·m³)`，
其中 m 和 n 分别较小和较大。逐元素缩放及范数运算为 O(mn)，开销相对较小。
实际实现若执行额外的矩阵乘法，也需计入。

**按优化器参数组确定应计入的矩阵。** Muon 作用于矩阵参数。一维归一化参数、偏置参数，以及通常情况下的嵌入和输出头
走 AdamW 路径，从此项中排除。误计嵌入矩阵会把估算放大数倍，因为长边等于词表大小。
第 3 节示例中，这会将估算从 0.1416 增至 0.4798 TFLOPs/step，约为正确估算的 3.4×。

## 3. 汇总 `hfu_extra_tflops_per_step`

```bash
python .agent/skills/perf-playbook/scripts/extra_flops.py \
    --spec extra_flops_spec.json --markdown --out extra_flops.json
```

`perf-playbook/extra-flops/v1` 规范中的每一项都必须包含 `source`。
脚本拒绝来源缺失的项，额外工作量须附推导才能作为证据。支持四种类型。

| kind | 用途 | 必填字段 |
|---|---|---|
| `newton_schulz` | Muon Newton–Schulz 迭代 | `steps`，以及 `shapes` 或 `shapes_file` |
| `matmul` | 显式矩阵乘法，例如路由修正 | `dims` = [m, k, n]，`count` 可选 |
| `forward_fraction` | 按前向工作量的比例估算选择性重计算 | `fraction`、`model_tflops_per_step_per_device` |
| `measured` | 通过性能分析直接测量的实际工作量 | `tflops_per_step` |

每项可设 `shard_devices`，表示均匀分担其工作的设备数。对未分片形状使用优化器分片数，
形状已代表单设备分片时设为 1。默认值为 1。输出包括逐项拆解、总量、可直接使用的
`hfu_extra_tflops_per_step:` 配置行。加 `--markdown` 时还会输出可放入 `templates/tuning-summary.md` 的推导块。

**按目标并行配置导出形状。** 分片后各设备驻留的形状需从实际配置确定。
能访问优化器时，直接读取其 Muon 参数组。名称过滤仅作备用，使用时核对数量是否符合实际参数组。

```python
import json

EXCLUDE = ("embed_tokens", "lm_head", "wte", "wpe")  # 嵌入和输出头使用 AdamW。

shapes = [list(p.shape) for name, p in model.named_parameters()
          if p.dim() == 2 and not any(key in name for key in EXCLUDE)]
with open("shapes.json", "w", encoding="utf-8") as handle:
    json.dump({"shapes": shapes}, handle)
```

不同模型系列可能使用共享权重或 `tok_embeddings`、`output` 等其他名称。误计一个嵌入矩阵就可能把额外工作量放大数倍。
先检查导出的数量和最大形状。

**实测示例。** 四层 Llama 结构，隐藏层大小 512、FFN 大小 1376、词表 32000、
5 次 Newton–Schulz 迭代和 1 台设备，共有 28 个符合条件的矩阵，成本为每步 `0.1416` TFLOPs。
误计 `embed_tokens` 和 `lm_head` 会变成 30 个矩阵、每步 `0.4798` TFLOPs。
一次核算错误就让同一模型表面上执行了约 3.4× 的优化器工作量，因此每项都须提供 `source`。

## 4. 按优先级采用优化技术

1. **排除回退。** 优化器阶段如有 AI CPU 执行或整数排序热点，先采用 [fusion-methodology.md](fusion-methodology.md)
   第 5 节的方法，这类开销可能远大于其他开销。
2. **Newton–Schulz 迭代次数。** FLOPs 与迭代次数成正比。减少迭代属于算法变更，
   需要正交化质量和收敛方面的证据，同时评估 loss 曲线和吞吐。
3. **优化器分片或卸载。** 将计算分布到更多设备，或将状态移出 HBM。
   计入 `feature-scenarios.md` 中设备空闲和优化器部分所述的主机往返成本。
4. **数据类型和布局。** 更改算法前，先处理 Newton–Schulz 矩阵乘法中低效的数据类型和非连续输入。
5. **同时考虑重计算。** 完整重计算配合开销较高的优化器可能使 HFU 远高于 MFU。
   判断低 MFU 是否源于执行缺陷前，先将两者计入 HFU。

### 分片矩阵优化器调度

用实际矩阵形状和通信组成员关系核对各计算归属 rank 的优化器追踪。
还原每个串行批次的归属、各归属 rank 中最大的 Newton–Schulz 工作量，以及每次集合通信移动的张量。
工作量小的 rank 可能在集合通信中等待另一 rank 正交化大矩阵。通过跨 rank 的设备追踪区分这种依赖和链路带宽不足。

对于均匀分片的矩阵，评估只把源切片发给各自负责计算的 rank，并只返回各目的 rank 所需的更新切片。
验证设备是否支持所需切分大小和布局。更改批量前，同时核算输入组装和更新缓冲区的容量。
保持优化器状态归属、迭代系数和参数更新算术固定。先用相同输入和状态的模块探针核对返回的更新分片，
再以匹配的数值门禁和独立、无 profiler 的复测比较完整训练步。运行时确认预期路径生效及布局受支持。
记录每项工作负载的实测吞吐和峰值显存。将逻辑负载估算与实测物理链路带宽分开。

## 5. 实测核算示例

一次采用大量矩阵运算优化器的稀疏 MoE 预训练利用率核查中，优化器是主要开销，正常运行的 PaLM MFU 约为 12%。
该观察适用于此配置。套用稠密模型的 40% 以上目标，会得出实测拆解无法解释的数倍差距。
按基线倍数或实测 Roofline 扣减设定目标，参见 [mfu-targets.md](mfu-targets.md) 第 3 节。

## 6. 相关资料

- 利用率口径、目标设定和瀑布式拆解见 [mfu-targets.md](mfu-targets.md)。
- 算子定位和计时边界见 [fusion-methodology.md](fusion-methodology.md)。
- 单步拆解和优化器阶段占比见 `profiling` Skill。
- 各场景的调优技术见 [feature-scenarios.md](feature-scenarios.md)。
