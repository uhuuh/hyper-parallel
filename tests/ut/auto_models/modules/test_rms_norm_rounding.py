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
"""Regression for normalization rounding before applying the learned scale."""
from unittest import mock

import torch
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from hyper_parallel.components.modules.rms_norm import RMSNorm


def _fused_reference(value, scale, epsilon):
    working = value.float()
    normalized = working * torch.rsqrt(working.square().mean(-1, keepdim=True) + epsilon)
    return (normalized * scale.float()).to(value.dtype)


def test_round_before_scale_preserves_forward_and_all_gradients():
    """BF16 source rounding and parameter identity survive module replacement."""
    torch.manual_seed(42)
    source = LlamaRMSNorm(16, eps=1e-5).to(dtype=torch.bfloat16)
    source.weight.data.uniform_(0.5, 1.5)
    replacement = RMSNorm(module=source, round_before_scale=True)
    assert replacement.weight is source.weight
    left = torch.randn(2, 7, 16, dtype=torch.bfloat16, requires_grad=True)
    right = left.detach().clone().requires_grad_()
    expected = source(left)
    expected.sum().backward()
    expected_weight_grad = source.weight.grad.clone()
    source.weight.grad = None
    with mock.patch("hyper_parallel.components.modules.rms_norm.rms_norm", side_effect=_fused_reference):
        actual = replacement(right)
        actual.sum().backward()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(right.grad, left.grad, rtol=0, atol=0)
    torch.testing.assert_close(source.weight.grad, expected_weight_grad, rtol=0, atol=0)


def test_default_uses_the_original_fused_scale_path():
    """The existing direct fused path remains the default."""
    source = LlamaRMSNorm(16)
    replacement = RMSNorm(module=source)
    value = torch.randn(2, 16)
    with mock.patch("hyper_parallel.components.modules.rms_norm.rms_norm", return_value=value) as fused:
        assert replacement(value) is value
    assert fused.call_args.args[1] is source.weight
