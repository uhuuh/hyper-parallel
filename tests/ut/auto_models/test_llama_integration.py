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

"""CPU regression tests for Llama materialization and optional chunk loss."""
import copy
import unittest

import torch
from torch import nn
from torch.nn import functional
from transformers import LlamaConfig, LlamaForCausalLM

from hyper_parallel.models._transformers.model_builder import _move_model_to_device
from hyper_parallel.models.llama.adapter.chunked_loss import bind_chunk_loss
from hyper_parallel.models.llama.adapter.materialization import register_rotary_materialization
from hyper_parallel.models.materialization import MaterializationContext, rebuild_materialized_state


def _config() -> LlamaConfig:
    return LlamaConfig.from_dict({
        "vocab_size": 37, "hidden_size": 24, "intermediate_size": 48,
        "num_hidden_layers": 2, "num_attention_heads": 3, "num_key_value_heads": 1,
        "head_dim": 8, "tie_word_embeddings": True, "attn_implementation": "sdpa",
    })


class TestLlamaIntegration(unittest.TestCase):
    """Use independent HF outputs and full-logits gradients as oracles."""

    def test_meta_aliases_preserve_shared_and_distinct_parameters(self) -> None:
        """Materializing shared storage must not merge independent parameters."""
        with torch.device("meta"):
            model = nn.Module()
            model.first = nn.Linear(4, 4, bias=False)
            model.second = nn.Linear(4, 4, bias=False)
            model.third = nn.Linear(4, 4, bias=False)
            model.second.weight = model.first.weight
        _move_model_to_device(model, True, torch.device("cpu"))
        self.assertIs(model.first.weight, model.second.weight)
        self.assertIsNot(model.first.weight, model.third.weight)
        self.assertFalse(model.first.weight.is_meta)

    def test_materialization_restores_rotary_without_changing_checkpoint_state(self) -> None:
        """Rebuild derived state and match the independent HF forward exactly."""
        torch.manual_seed(7)
        reference = LlamaForCausalLM(_config()).eval()
        with torch.device("meta"):
            candidate = LlamaForCausalLM(_config()).eval()
        register_rotary_materialization(candidate)
        _move_model_to_device(candidate, True, torch.device("cpu"))
        candidate.load_state_dict(reference.state_dict())
        before = {name: value.clone() for name, value in candidate.state_dict().items()}
        rebuild_materialized_state(candidate, MaterializationContext(
            reason="checkpoint_load", device=torch.device("cpu")))
        for name, value in candidate.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        for name, value in reference.named_buffers():
            torch.testing.assert_close(candidate.get_buffer(name), value, rtol=0, atol=0)
        tokens = torch.tensor([[1, 2, 4, 5, 8]])
        with torch.no_grad():
            torch.testing.assert_close(candidate(tokens).logits, reference(tokens).logits, rtol=0, atol=0)
        self.assertIs(candidate.lm_head.weight, candidate.model.embed_tokens.weight)
        self.assertFalse(any("inv_freq" in name for name in candidate.state_dict()))

    def test_chunk_loss_matches_independent_masked_loss_and_all_gradients(self) -> None:
        """Exercise uneven chunks, ignored targets and tied embedding gradients."""
        torch.manual_seed(11)
        reference = LlamaForCausalLM(_config()).eval()
        candidate = copy.deepcopy(reference)
        bind_chunk_loss(candidate)
        tokens = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        targets = torch.tensor([[2, 3, 4, 5, 6], [4, 3, 2, 1, 0]])
        mask = torch.ones_like(targets, dtype=torch.bool)
        mask[0, 2] = False
        expected = functional.cross_entropy(reference(tokens).logits.flatten(0, 1),
                                            targets.masked_fill(~mask, -100).flatten(), reduction="sum")
        actual = candidate(input_ids=tokens, chunk_loss_targets=targets,
                           chunk_loss_mask=mask, chunk_loss_chunk_size=3)
        torch.testing.assert_close(actual.loss_sum, expected, rtol=1e-6, atol=1e-6)
        self.assertEqual(actual.valid_token_count.item(), 9)
        expected.backward()
        actual.loss_sum.backward()
        for name, parameter in candidate.named_parameters():
            torch.testing.assert_close(parameter.grad, reference.get_parameter(name).grad,
                                       rtol=2e-5, atol=2e-6)
        with torch.no_grad():
            torch.testing.assert_close(candidate(tokens).logits, reference(tokens).logits, rtol=0, atol=0)

    def test_chunk_loss_rejects_cache_and_misaligned_targets(self) -> None:
        """Fail explicitly on unsupported inference state and incorrect labels."""
        model = LlamaForCausalLM(_config()).eval()
        bind_chunk_loss(model)
        tokens = torch.tensor([[1, 2, 3]])
        with self.assertRaisesRegex(ValueError, "KV cache"):
            model(input_ids=tokens, chunk_loss_targets=tokens, use_cache=True)
        with self.assertRaisesRegex(ValueError, "targets must match"):
            model(input_ids=tokens, chunk_loss_targets=tokens[:, :2])
