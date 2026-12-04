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

"""Restore Llama rotary buffers through the declared materialization lifecycle."""
from torch import nn
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from hyper_parallel.models.materialization import register_rebuildable_buffer


def register_rotary_materialization(model: nn.Module) -> None:
    """Declare deterministic, non-persistent rotary state before storage allocation."""
    for module in model.modules():
        if not isinstance(module, LlamaRotaryEmbedding):
            continue
        reference = LlamaRotaryEmbedding(config=module.config, device="cpu")
        for name, value in reference.named_buffers(remove_duplicate=False):
            register_rebuildable_buffer(module, name, value=value, persistent=False)
