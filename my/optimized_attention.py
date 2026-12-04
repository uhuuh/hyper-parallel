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
"""Select the existing HP causal attention implementation at unchanged HF boundaries."""
from functools import partial
from transformers import AttentionInterface
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from my.build_model import build_hf_causal_lm
from hyper_parallel.components.functional.npu_fusion_attention import npu_fusion_attention_forward

def native_attention(module, query, key, value, attention_mask, *, variant, dropout=0.0, scaling=None, **kwargs):
    if attention_mask is not None or query.shape[2] != key.shape[2] or dropout != 0:
        raise ValueError('This performance adapter requires unpadded equal-length causal rows and zero dropout')
    if variant == 'hp_bnsd3':
        return npu_fusion_attention_forward(module, query, key, value, None, dropout=dropout, scaling=scaling, sparse_mode=3, pre_tokens=2147483647, next_tokens=0, is_causal=True)
    if variant == 'hp_tnd3':
        batch, length = (query.shape[0], query.shape[2])
        cumulative = tuple((index * length for index in range(batch + 1)))
        return npu_fusion_attention_forward(module, query, key, value, None, dropout=dropout, scaling=scaling, cu_seq_lens_q=cumulative, cu_seq_lens_k=cumulative, pre_tokens=2147483647, next_tokens=0, is_causal=True)
    raise ValueError(f'Unknown measured attention variant: {variant}')

def build_model(*, attn_implementation, **kwargs):
    if attn_implementation not in ('hp_bnsd3', 'hp_tnd3'):
        raise ValueError('Only independently measured native attention variants are selectable')
    AttentionInterface.register(attn_implementation, partial(native_attention, variant=attn_implementation))
    ALL_MASK_ATTENTION_FUNCTIONS.register(attn_implementation, ALL_MASK_ATTENTION_FUNCTIONS['flash_attention_2'])
    model = build_hf_causal_lm(attn_implementation='flash_attention_2', **kwargs)
    model.set_attn_implementation(attn_implementation)
    model.config.hp_attention_variant = attn_implementation
    return model
