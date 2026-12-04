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
"""Keep requested compressed causal mode and default attention semantics distinct."""

from types import SimpleNamespace
import unittest

import torch

from hyper_parallel.components.functional.npu_fusion_attention import (
    _FusionAttentionContext,
    _prepare_fusion_attention_context,
)


class TestCausalAttentionMode(unittest.TestCase):
    """Cover the opt-in path and the existing causal/window defaults."""

    def _context(
        self, length: int = 8, key_length: int | None = None, **options
    ) -> _FusionAttentionContext:
        key_length = length if key_length is None else key_length
        query = torch.empty(1, 3, length, 4)
        key = torch.empty(1, 1, key_length, 4)
        return _prepare_fusion_attention_context(
            SimpleNamespace(is_causal=True), query, key, key, None, options
        )

    def test_requested_right_aligned_causal_mode_uses_compressed_2d_mask(self) -> None:
        """An explicit mode survives preparation with the kernel's required mask rank."""
        for length in [8, 4096]:
            with self.subTest(length=length):
                context = self._context(length, sparse_mode=3)
                self.assertEqual(context.sparse_mode, 3)
                self.assertEqual(context.input_layout, "BNSD")
                self.assertEqual(tuple(context.attention_mask.shape), (2048, 2048))
                self.assertFalse(context.attention_mask[0, 0])
                self.assertTrue(context.attention_mask[0, 1])
                self.assertFalse(context.attention_mask[1, 0])

    def test_unspecified_mode_preserves_prior_short_and_long_paths(self) -> None:
        """Existing callers retain explicit short masks and compressed long masks."""
        short = self._context()
        self.assertEqual(short.sparse_mode, 0)
        self.assertEqual(tuple(short.attention_mask.shape), (8, 8))
        long = self._context(4096)
        self.assertEqual(long.sparse_mode, 2)
        self.assertEqual(tuple(long.attention_mask.shape), (2048, 2048))

    def test_unequal_lengths_keep_explicit_right_aligned_mask(self) -> None:
        """A decoding-shaped input keeps its correct query offset."""
        context = self._context(8, 16, sparse_mode=3)
        self.assertEqual(context.sparse_mode, 0)
        self.assertEqual(tuple(context.attention_mask.shape), (8, 16))
        self.assertFalse(context.attention_mask[0, 8])
        self.assertTrue(context.attention_mask[0, 9])

    def test_sliding_window_preserves_band_mode(self) -> None:
        """Window semantics take precedence over the full-causal preference."""
        context = self._context(4096, sparse_mode=3, sliding_window=128)
        self.assertEqual(context.sparse_mode, 4)
        self.assertEqual(context.pre_tokens, 127)
