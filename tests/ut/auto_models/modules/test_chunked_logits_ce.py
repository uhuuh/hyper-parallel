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
"""FP32 objective, BF16 boundaries and complete first-order gradients."""

from types import SimpleNamespace

import pytest
import torch
from transformers.loss.loss_utils import ForCausalLMLoss

from hyper_parallel.components.losses.chunked_logits_ce import ChunkedLogitsCrossEntropyLoss


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize("fusion", [False, True])
def test_full_objective_and_every_logit_gradient(dtype, shifted, fusion):
    """Chunk tails, ignored labels and scaled backward match the HF objective."""
    torch.manual_seed(42)
    left = torch.randn(2, 7, 19, dtype=dtype, requires_grad=True)
    right = left.detach().clone().requires_grad_()
    labels = torch.randint(0, 19, (2, 7))
    labels[0, 2] = -100
    expected = ForCausalLMLoss(left, labels, 19, shift_labels=labels if shifted else None)
    criterion = ChunkedLogitsCrossEntropyLoss(chunk_rows=3, labels_are_shifted=shifted, use_npu_fusion=fusion)
    actual = criterion(model_output=SimpleNamespace(logits=right), labels=labels)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    (expected * 13).backward()
    (actual * 13).backward()
    torch.testing.assert_close(left.grad, right.grad, rtol=1e-6, atol=1e-6)
    assert criterion.execution_stats() == {
        "chunk_rows": 3, "forward_calls": 1, "fused_sum_calls": 0, "forward_chunks": 5, "backward_chunks": 5,
    }


def test_all_ignored_and_single_valid_target():
    """Empty supervision is zero; a valid first target remains trainable."""
    for valid in [False, True]:
        logits = torch.randn(2, 7, 19, requires_grad=True)
        labels = torch.full((2, 7), -100)
        if valid:
            labels[0, 0] = 3
        criterion = ChunkedLogitsCrossEntropyLoss(chunk_rows=5, labels_are_shifted=True)
        loss = criterion(model_output=SimpleNamespace(logits=logits), labels=labels)
        assert torch.isfinite(loss)
        loss.backward()
        assert torch.isfinite(logits.grad).all()
        if not valid:
            assert loss.item() == 0
            assert torch.equal(logits.grad, torch.zeros_like(logits))
