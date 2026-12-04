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
"""Restore native Llama rotary state without changing its checkpoint contract."""

import torch
from torch import nn
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from hyper_parallel.models.materialization import register_rebuildable_buffer


def register_rotary_materialization(model: nn.Module) -> None:
    """Declare the authoritative CPU values of non-persistent rotary buffers."""
    for module in model.modules():
        if not isinstance(module, LlamaRotaryEmbedding):
            continue
        with torch.device("cpu"):
            reference = type(module)(module.config, device="cpu")
        for name, value in reference.named_buffers(recurse=False):
            register_rebuildable_buffer(
                module, name, value=value.to(dtype=module.get_buffer(name).dtype), persistent=False,
            )
