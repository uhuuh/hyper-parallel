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
"""Experiment-only Llama attention replacement retaining separate projection parameters."""
import torch
from torch import nn
from transformers.models.llama.modeling_llama import ALL_ATTENTION_FUNCTIONS, apply_rotary_pos_emb as native_rotary, eager_attention_forward
from hyper_parallel.models.replacement import module_replacement
from hyper_parallel.components.functional.rotary_embedding import apply_rotary_pos_emb as fused_rotary

def apply_rotary_pos_emb(q, k, cos, sin):
    if q.device.type == 'npu' and q.dtype == torch.bfloat16 and (q.shape[-1] == cos.shape[-1]):
        return fused_rotary(q, k, cos, sin)
    return native_rotary(q, k, cos, sin)

@module_replacement
class RotaryKVAttention(nn.Module):

    def __init__(self, *, module, module_fqn='', context=None):
        super().__init__()
        del module_fqn, context
        for name in ('config', 'layer_idx', 'head_dim', 'num_key_value_groups', 'scaling', 'attention_dropout', 'is_causal'):
            setattr(self, name, getattr(module, name))
        self.q_proj = module.q_proj
        self.k_proj = module.k_proj
        self.v_proj = module.v_proj
        self.o_proj = module.o_proj
        if self.k_proj.bias is not None or self.v_proj.bias is not None:
            raise ValueError('Experimental K/V projection requires bias-free weights')
        self.train(module.training)

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, past_key_values=None, **kwargs):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states, value_states = torch.nn.functional.linear(hidden_states, torch.cat((self.k_proj.weight, self.v_proj.weight), dim=0)).chunk(2, dim=-1)
        key_states = key_states.reshape(hidden_shape).transpose(1, 2)
        value_states = value_states.reshape(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = (apply_rotary_pos_emb if self.layer_idx >= 8 else native_rotary)(query_states, key_states, cos, sin)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        attn_output, attn_weights = attention_interface(self, query_states, key_states, value_states, attention_mask, dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling, **kwargs)
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return (self.o_proj(attn_output), attn_weights)
