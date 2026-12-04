# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Experiment-only round-preserving SiLU multiply with exact native SiLU backward."""
import torch
import triton
import triton.language as tl
from torch import nn
from torch.autograd.function import once_differentiable
from hyper_parallel.models.replacement import module_replacement

@triton.jit
def forward_kernel(X, U, Y, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    u = tl.load(U + i, i < N, 0).to(tl.float32)
    s = (x / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, s * u, i < N)

@triton.jit
def backward_kernel(X, U, D, G, H, N: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(X + i, i < N, 0).to(tl.float32)
    u = tl.load(U + i, i < N, 0).to(tl.float32)
    d = tl.load(D + i, i < N, 0).to(tl.float32)
    s = (x / (1.0 + tl.exp(-x))).to(tl.bfloat16).to(tl.float32)
    tl.store(G + i, d * u, i < N)
    tl.store(H + i, d * s, i < N)

class FusedActivation(torch.autograd.Function):

    @staticmethod
    def forward(ctx, gate, up):
        ctx.save_for_backward(gate, up)
        out = torch.empty_like(gate)
        forward_kernel[triton.cdiv(gate.numel(), 16384),](gate, up, out, gate.numel(), 16384)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        gate, up = ctx.saved_tensors
        pre = torch.empty_like(gate)
        dup = torch.empty_like(up)
        backward_kernel[triton.cdiv(gate.numel(), 8192),](gate, up, dy, pre, dup, gate.numel(), 8192)
        return (torch.ops.aten.silu_backward.default(pre, gate), dup)

@module_replacement
class SwiGLUMLP(nn.Module):

    def __init__(self, *, module, module_fqn='', context=None):
        super().__init__()
        del module_fqn, context
        if module.config.hidden_act != 'silu':
            raise ValueError('Requires SiLU')
        self.config = module.config
        self.hidden_size = module.hidden_size
        self.intermediate_size = module.intermediate_size
        self.gate_proj = module.gate_proj
        self.up_proj = module.up_proj
        self.down_proj = module.down_proj
        self.act_fn = module.act_fn
        self.train(module.training)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if gate.device.type == 'npu' and gate.dtype == torch.bfloat16 and gate.is_contiguous() and up.is_contiguous():
            activation = FusedActivation.apply(gate, up)
        else:
            activation = torch.nn.functional.silu(gate) * up
        return self.down_proj(activation)
