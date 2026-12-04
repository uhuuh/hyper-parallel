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
"""Keep complete independent rows for the fixed 4K performance workload."""

from collections.abc import Mapping, Sequence
from typing import Any
import hashlib

import torch
from torch.utils.data import default_collate


def build_collator(mesh_context: Any = None):
    """Build row collation without concatenating independent sequences."""
    del mesh_context
    return collate


def collate(samples: Sequence[Mapping[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """Stack complete rows and declare their cumulative boundaries."""
    if any(tuple(sample["input_ids"].shape) != (4096,) for sample in samples):
        raise ValueError("The declared workload requires complete 4096-token rows")
    batch = default_collate(samples)
    batch["cu_seq_lens"] = torch.arange(len(samples) + 1, dtype=torch.int32) * 4096
    return batch


class FixedWindowTransform:
    """Select one complete input/next-token-label window per source document."""

    max_seq_len = 4096

    def __init__(
        self, tokenizer: Any, max_seq_len: int = 4096, chat_template: Any = None,
        pretokenized_path: str | None = None,
    ) -> None:
        """Pin the benchmark length and accept Trainer-injected model assets."""
        del chat_template
        if max_seq_len != 4096:
            raise ValueError("This benchmark transform supports sequence length4096")
        self.tokenizer = tokenizer
        self.cache_hits = 0
        self.cached_tokens = None
        self.document_indices = {}
        if pretokenized_path:
            payload = torch.load(pretokenized_path, map_location="cpu", weights_only=True)
            self.cached_tokens = payload["tokens"]
            if self.cached_tokens.ndim != 2 or self.cached_tokens.shape[1] != 4097:
                raise ValueError("Cached token windows must have shape [documents,4097]")
            self.document_indices = {key: index for index, key in enumerate(payload["document_sha256"])}

    def is_valid_sample(self, sample: Mapping[str, Any]) -> bool:
        """Accept text records before applying the complete-window assertion."""
        return isinstance(sample.get("text"), str) and bool(sample["text"])

    def __call__(self, sample: Mapping[str, Any]) -> list[dict[str, torch.Tensor]]:
        """Return the single-sample list required by the mapping Dataset."""
        if self.cached_tokens is not None:
            key = hashlib.sha256(sample["text"].encode()).hexdigest()
            values = self.cached_tokens[self.document_indices[key]]
            self.cache_hits += 1
            return [{"input_ids": values[:-1], "labels": values[1:]}]
        values = self.tokenizer.encode(sample["text"], add_special_tokens=False)[:4097]
        if len(values) != 4097:
            raise ValueError("Every benchmark document must contain a complete 4097-token window")
        values = torch.tensor(values, dtype=torch.long)
        return [{"input_ids": values[:-1], "labels": values[1:]}]
