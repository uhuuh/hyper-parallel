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
"""Recompute FP32 cross-entropy in token chunks while retaining full logits."""

from collections.abc import Mapping
from typing import Any

import torch  # pylint: disable=forbidden-backend-import
from torch.autograd.function import once_differentiable
from torch.nn import functional


class _ChunkedLogitsCrossEntropy(torch.autograd.Function):
    """Retain only input logits/targets and produce one gradient buffer."""

    @staticmethod
    def forward(ctx, logits, targets, chunk_rows, owner):
        flat = logits.reshape(-1, logits.shape[-1])
        targets = targets.reshape(-1)
        valid = targets.ne(-100).sum().clamp_min(1)
        total = torch.zeros((), dtype=torch.float32, device=logits.device)
        for start in range(0, flat.shape[0], chunk_rows):
            total += owner.sum_loss(flat[start:start + chunk_rows].float(), targets[start:start + chunk_rows])
            owner.forward_chunks += 1
        ctx.save_for_backward(logits, targets, valid)
        ctx.chunk_rows = chunk_rows
        ctx.owner = owner
        return total / valid

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        logits, targets, valid = ctx.saved_tensors
        flat = logits.reshape(-1, logits.shape[-1])
        gradient = torch.empty_like(logits)
        flat_gradient = gradient.reshape_as(flat)
        scale = grad_output.float() / valid
        for start in range(0, flat.shape[0], ctx.chunk_rows):
            stop = start + ctx.chunk_rows
            with torch.enable_grad():
                scores = flat[start:stop].detach().float().requires_grad_(True)
                loss = ctx.owner.sum_loss(scores, targets[start:stop])
                chunk_gradient, = torch.autograd.grad(loss, scores, grad_outputs=scale)
            flat_gradient[start:stop].copy_(chunk_gradient)
            ctx.owner.backward_chunks += 1
            del scores, loss, chunk_gradient
        return gradient, None, None, None


class ChunkedLogitsCrossEntropyLoss(torch.nn.Module):
    """Keep the complete vocabulary projection but bound FP32 loss memory.

    The backward recomputes the FP32 loss one token chunk at a time. A single
    full input-dtype gradient buffer avoids repeated full-size slice gradients.
    Only first-order differentiation is supported.
    """

    def __init__(
        self, *, chunk_rows: int = 4096, labels_are_shifted: bool = False, use_npu_fusion: bool = False
    ) -> None:
        """Declare the token chunk size and explicit causal-label alignment."""
        super().__init__()
        if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
            raise ValueError("chunk_rows must be a positive integer")
        self.use_npu_fusion = use_npu_fusion
        self.fused_sum_calls = 0
        self.chunk_rows = chunk_rows
        self.labels_are_shifted = labels_are_shifted
        self.forward_calls = 0
        self.forward_chunks = 0
        self.backward_chunks = 0

    def sum_loss(self, scores: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Select optional NPU fusion without changing FP32 sum semantics."""
        if self.use_npu_fusion and scores.device.type == "npu":
            import torch_npu  # pylint: disable=import-outside-toplevel
            self.fused_sum_calls += 1
            return torch_npu.npu_cross_entropy_loss(scores, targets, reduction="sum")[0].reshape(())
        return functional.cross_entropy(scores, targets, ignore_index=-100, reduction="sum")

    @property
    def fused_calls(self) -> int:
        """Expose actual fused-kernel invocations to the execution observer."""
        return self.fused_sum_calls

    def prepare_model_inputs(
        self, model_inputs: Mapping[str, Any], loss_inputs: Mapping[str, Any]
    ) -> dict[str, Any]:
        """Request full logits and leave supervision to this Trainer component."""
        del loss_inputs
        return {name: value for name, value in model_inputs.items() if name not in ("labels", "shift_labels")}

    def forward(self, *, model_output: Any, labels: torch.Tensor) -> torch.Tensor:
        """Apply the source causal alignment and FP32 mean objective exactly once."""
        logits = model_output.logits
        targets = labels
        if targets is None:
            raise ValueError("ChunkedLogitsCrossEntropyLoss requires labels")
        if not self.labels_are_shifted:
            targets = functional.pad(targets, (0, 1), value=-100)[..., 1:].contiguous()
        targets = targets.to(device=logits.device)
        self.forward_calls += 1
        return _ChunkedLogitsCrossEntropy.apply(logits, targets, self.chunk_rows, self)

    def execution_stats(self) -> dict[str, int]:
        """Expose positive chunk execution evidence to the training observer."""
        return {"chunk_rows": self.chunk_rows, "forward_calls": self.forward_calls, "fused_sum_calls": self.fused_sum_calls,
                "forward_chunks": self.forward_chunks, "backward_chunks": self.backward_chunks}
