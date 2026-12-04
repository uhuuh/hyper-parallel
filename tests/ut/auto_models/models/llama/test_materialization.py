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
"""CPU regression coverage for Llama derived rotary buffers."""

import unittest

import torch
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

from hyper_parallel.models.llama.adapter.materialization import register_rotary_materialization
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state
from hyper_parallel.models.registry import get_model_adapter


class TestLlamaMaterialization(unittest.TestCase):
    """Require exact native values after empty allocation and repeated rebuild."""

    def test_native_rotary_buffers_survive_meta_materialization(self) -> None:
        """Both buffers stay non-persistent and match the authoritative constructor."""
        config = LlamaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=2)
        reference = LlamaRotaryEmbedding(config, device="cpu")
        with torch.device("meta"):
            rotary = LlamaRotaryEmbedding(config, device="meta")
        register_rotary_materialization(rotary)
        rotary.to_empty(device="cpu")
        context = MaterializationContext(reason="checkpoint_load", device=torch.device("cpu"))
        rebuild_materialized_state(rotary, context)
        for name, expected in reference.named_buffers():
            self.assertTrue(torch.equal(rotary.get_buffer(name), expected), name)
            self.assertNotIn(name, rotary.state_dict())
        first = rotary.inv_freq.clone()
        rebuild_materialized_state(rotary, context)
        self.assertTrue(torch.equal(rotary.inv_freq, first))

    def test_materialization_provider_is_discoverable(self) -> None:
        """Family discovery needs no central-registry family branch."""
        adapter = get_model_adapter("llama")
        self.assertIs(adapter.materialization, register_rotary_materialization)
