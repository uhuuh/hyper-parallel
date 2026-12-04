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

"""Llama adaptation of the generic no-full-logits loss protocol."""
from __future__ import annotations

import functools
from typing import Any

import torch
from torch import nn

from hyper_parallel.components.losses.chunked_cross_entropy import ChunkedCausalLMOutput, chunked_cross_entropy
from hyper_parallel.distributed._builder.forward_rewriter import _ForwardRewriteRequest, _commit_forward_rewrite


def _chunk_forward(
    model: nn.Module,
    *,
    chunk_loss_targets: torch.Tensor,
    chunk_loss_mask: torch.Tensor | None = None,
    chunk_loss_chunk_size: int = 1024,
    chunk_loss_ignore_index: int = -100,
    **kwargs: Any,
) -> ChunkedCausalLMOutput:
    """Evaluate preshifted CE directly from final decoder hidden states."""
    if kwargs.pop("use_cache", False) or kwargs.get("past_key_values") is not None:
        raise ValueError("Llama chunk loss training does not support KV cache")
    if kwargs.pop("logits_to_keep", 0) != 0:
        raise ValueError("Llama chunk loss requires all training positions")
    if "labels" in kwargs or "shift_labels" in kwargs:
        raise ValueError("Llama chunk loss consumes only preshifted chunk_loss_targets")
    outputs = model.model(**kwargs, use_cache=False)
    hidden = outputs.last_hidden_state
    targets = chunk_loss_targets
    if hidden.shape[:2] != targets.shape:
        raise ValueError("Llama chunk loss targets must match hidden batch and sequence")
    if chunk_loss_mask is not None:
        if chunk_loss_mask.shape != targets.shape:
            raise ValueError("Llama chunk loss mask must match targets")
        targets = targets.masked_fill(~chunk_loss_mask.bool(), chunk_loss_ignore_index)
    loss_sum = chunked_cross_entropy(
        hidden, targets, model.lm_head.weight,
        chunk_size=chunk_loss_chunk_size, ignore_index=chunk_loss_ignore_index,
    )
    return ChunkedCausalLMOutput(
        loss_sum=loss_sum,
        valid_token_count=targets.ne(chunk_loss_ignore_index).sum(),
        logits=None,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
    )


def bind_chunk_loss(model: nn.Module) -> None:
    """Bind optional chunk loss without changing ordinary HF forwards."""
    if getattr(model, "_hp_llama_chunk_loss_bound", False):
        return
    if getattr(model.config, "model_type", None) != "llama":
        raise TypeError("Llama loss adapter requires model_type=llama")
    if not isinstance(getattr(model, "model", None), nn.Module):
        raise TypeError("Llama loss adapter requires model.model")
    if not isinstance(model.lm_head, nn.Linear) or model.lm_head.bias is not None:
        raise TypeError("Llama loss adapter requires a bias-free linear lm_head")
    original_forward = model.forward

    @functools.wraps(original_forward)
    def loss_aware_forward(*args: Any, **kwargs: Any) -> Any:
        if "chunk_loss_targets" not in kwargs:
            return original_forward(*args, **kwargs)
        if args:
            raise TypeError("Llama chunk loss requires keyword model inputs")
        return _chunk_forward(model, **kwargs)

    _commit_forward_rewrite(_ForwardRewriteRequest(
        model, loss_aware_forward, companion_attrs={"_hp_llama_chunk_loss_bound": True},
    ))
