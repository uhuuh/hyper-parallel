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
"""Fixed independent rows for the benchmark."""
import torch
from torch.utils.data import default_collate


def build_collator(mesh_context=None):
    """Return a collator preserving independent attention rows."""
    del mesh_context
    return collate


def collate(samples):
    """Stack fixed rows and preserve sequence boundaries."""
    batch = default_collate(samples)
    batch['cu_seq_lens'] = torch.arange(len(samples) + 1, dtype=torch.int32) * batch['input_ids'].shape[1]
    return batch


class FixedTokens:
    """Read prepared benchmark rows without changing labels."""

    def __init__(self, tokenizer, token_path, max_seq_len, **kwargs):
        del tokenizer, kwargs
        self.tokens = torch.load(token_path, map_location='cpu', weights_only=True)
        self.max_seq_len = max_seq_len
        if self.tokens.ndim != 2 or self.tokens.shape[1] != max_seq_len + 1:
            raise ValueError('Prepared token geometry does not match the requested sequence length')

    def is_valid_sample(self, sample):
        """Accept the prepared row index."""
        return 'text' in sample

    def __call__(self, sample):
        row = self.tokens[int(sample['text'])]
        return [{'input_ids': row[:-1], 'labels': row[1:]}]
