# coding=utf-8
# Copyright 2023 Mistral AI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""PyTorch Mistral model."""
import sys, os
sys.path.append(os.path.dirname(__file__))
import math
from typing import List, Optional, Tuple, Union

import torch
import torch.utils.checkpoint
from torch import nn
from torch.nn import CrossEntropyLoss
from Smoothquant.group_quant import GroupQLinear, QuantTensor
from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache, SlidingWindowCache, StaticCache
from transformers.generation import GenerationMixin
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_attn_mask_utils import AttentionMaskConverter
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
    QuestionAnsweringModelOutput,
    SequenceClassifierOutputWithPast,
    TokenClassifierOutput,
)
from transformers.processing_utils import Unpack
from typing import Callable, Optional, Union
from transformers.modeling_utils import PreTrainedModel
from transformers.utils import (
    add_code_sample_docstrings,
    add_start_docstrings,
    add_start_docstrings_to_model_forward,
    is_flash_attn_2_available,
    is_flash_attn_greater_or_equal_2_10,
    logging,
    replace_return_docstrings,
)
from transformers.models.mistral.configuration_mistral import MistralConfig
from transformers.models.mistral.modeling_mistral import MistralRotaryEmbedding

try:
    from transformers.models.mistral.modeling_mistral import (
        ALL_ATTENTION_FUNCTIONS,
        eager_attention_forward,
    )
except ImportError:
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    except ImportError:
        ALL_ATTENTION_FUNCTIONS = {}
    eager_attention_forward = None
if is_flash_attn_2_available():
    from transformers.modeling_flash_attention_utils import _flash_attention_forward

logger = logging.get_logger(__name__)

_CHECKPOINT_FOR_DOC = "mistralai/Mistral-7B-v0.1"
_CONFIG_FOR_DOC = "MistralConfig"


# Copied from transformers.models.llama.modeling_llama.LlamaRMSNorm with Llama->Mistral
class MistralRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        MistralRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"

    @torch.no_grad()
    # copied from transformers.models.llama.modeling_llama.LlamaRotaryEmbedding.forward
    # TODO(joao): add me back asap :)
    def forward(self, x, position_ids):
        # x: [bs, num_attention_heads, seq_len, head_size]
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        position_ids_expanded = position_ids[:, None, :].float()
        # Force float32 since bfloat16 loses precision on long contexts
        # See https://github.com/huggingface/transformers/pull/29285
        device_type = x.device.type
        device_type = device_type if isinstance(device_type, str) and device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos()
            sin = emb.sin()
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


# Copied from transformers.models.llama.modeling_llama.rotate_half
def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# Copied from transformers.models.llama.modeling_llama.apply_rotary_pos_emb
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
        **kwargs,
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights

class QuantMistralMLP(nn.Module):
    def __init__(self, float_mlp, config, args, QClass=None):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.fake_quant = args.fake_quant
        self.intermediate_size = config.intermediate_size
        self.gate_proj = GroupQLinear.from_float(float_mlp.gate_proj, args, QClass=QClass)
        self.up_proj = GroupQLinear.from_float(float_mlp.up_proj, args, QClass=QClass)
        self.down_proj = GroupQLinear.from_float(float_mlp.down_proj, args, QClass=QClass)
        # self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        # self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        # self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        if not self.fake_quant:
            x_quant = QuantTensor(hidden_state)
            gate_q = self.gate_proj(x_quant)  # QuantTensor

            up_q = self.up_proj(x_quant)

            activation = self.act_fn(gate_q.dequantize()) * up_q.dequantize()
            hidden_f = QuantTensor(activation)

            out_q = self.down_proj(hidden_f)
            return out_q.dequantize()
        else:
            gate_q = self.gate_proj(hidden_state)
            up_q = self.up_proj(hidden_state)
            out_q = self.down_proj(self.act_fn(gate_q) * up_q)
            return out_q
        # return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))


# Copied from transformers.models.llama.modeling_llama.repeat_kv
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


# class QuantMistralAttention(nn.Module):
#     """
#     Multi-headed attention from 'Attention Is All You Need' paper. Modified to use sliding window attention: Longformer
#     and "Generating Long Sequences with Sparse Transformers".
#     """

#     def __init__(self, float_attention, config: MistralConfig, layer_idx: Optional[int] = None, args=None, QClass=None):
#         super().__init__()
#         self.config = config
#         self.layer_idx = layer_idx
#         if layer_idx is None:
#             logger.warning_once(
#                 f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
#                 "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
#                 "when creating this class."
#             )

#         self.attention_dropout = config.attention_dropout
#         self.hidden_size = config.hidden_size
#         self.num_heads = config.num_attention_heads
#         self.head_dim = config.head_dim
#         self.num_key_value_heads = config.num_key_value_heads
#         self.num_key_value_groups = self.num_heads // self.num_key_value_heads
#         self.scaling = self.head_dim ** -0.5
#         self.max_position_embeddings = config.max_position_embeddings
#         # self.rope_theta = _get_rope_theta(config)
#         self.is_causal = True

#         self.q_proj = GroupQLinear.from_float(float_attention.q_proj, args, QClass=QClass)
#         self.k_proj = GroupQLinear.from_float(float_attention.k_proj, args, QClass=QClass)
#         self.v_proj = GroupQLinear.from_float(float_attention.v_proj, args, QClass=QClass)
#         self.o_proj = GroupQLinear.from_float(float_attention.o_proj, args, QClass=QClass)
#         # self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
#         # self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
#         # self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
#         # self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
#         self.fake_quant = args.fake_quant

#         # self.rotary_emb = MistralRotaryEmbedding(
#         #     self.head_dim,
#         #     max_position_embeddings=self.max_position_embeddings,
#         #     base=self.rope_theta,
#         # )
#         self.rotary_emb = MistralRotaryEmbedding(config=config)

#     def forward(
#         self,
#         hidden_states: torch.Tensor,
#         position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
#         attention_mask: Optional[torch.Tensor] = None,
#         past_key_value: Optional[Cache] = None,
#         cache_position: Optional[torch.LongTensor] = None,
#         position_ids: Optional[torch.LongTensor] = None,
#         output_attentions: bool = False,
#         use_cache: bool = False,
#         **kwargs,
#     ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
#         del use_cache
#         bsz, q_len, _ = hidden_states.size()
#         input_shape = hidden_states.shape[:-1]
#         hidden_shape = (*input_shape, -1, self.head_dim)

#         if not self.fake_quant:
#             q_hidden_states = QuantTensor(hidden_states)
#             query_states = self.q_proj(q_hidden_states)
#             key_states = self.k_proj(q_hidden_states)
#             value_states = self.v_proj(q_hidden_states)

#             query_states = query_states.dequantize().view(hidden_shape).transpose(1, 2)
#             key_states = key_states.dequantize().view(hidden_shape).transpose(1, 2)
#             value_states = value_states.dequantize().view(hidden_shape).transpose(1, 2)
#         else:
#             query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
#             key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
#             value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

#         if position_embeddings is None:
#             if position_ids is None:
#                 raise ValueError("position_ids must be provided when position_embeddings is None")
#             cos, sin = self.rotary_emb(value_states, position_ids)
#         else:
#             cos, sin = position_embeddings
#         query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

#         if past_key_value is not None:
#             # sin and cos are specific to RoPE models; cache_position needed for the static cache
#             cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
#             key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

#         attention_interface: Optional[Callable] = eager_attention_forward
#         if self.config._attn_implementation != "eager":
#             attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

#         if attention_interface is None:
#             key_states = repeat_kv(key_states, self.num_key_value_groups)
#             value_states = repeat_kv(value_states, self.num_key_value_groups)
#             attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
#             if attention_mask is not None:
#                 causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
#                 attn_weights = attn_weights + causal_mask
#             attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
#             attn_weights = nn.functional.dropout(
#                 attn_weights,
#                 p=0.0 if not self.training else self.attention_dropout,
#                 training=self.training,
#             )
#             attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()
#         else:
#             attn_output, attn_weights = attention_interface(
#                 self,
#                 query_states,
#                 key_states,
#                 value_states,
#                 attention_mask,
#                 dropout=0.0 if not self.training else self.attention_dropout,
#                 scaling=self.scaling,
#                 sliding_window=getattr(self.config, "sliding_window", None),
#                 **kwargs,
#             )

#         attn_output = attn_output.reshape(*input_shape, -1).contiguous()
#         if not output_attentions:
#             attn_weights = None

#         if not self.fake_quant:
#             attn_output = QuantTensor(attn_output)
#             attn_output = self.o_proj(attn_output)
#             return attn_output.dequantize(), attn_weights, past_key_value
#         else:
#             attn_output = self.o_proj(attn_output)
#             return attn_output, attn_weights, past_key_value
#         # return attn_output, attn_weights, past_key_value

class QuantMistralAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, float_attention, config: MistralConfig, layer_idx: Optional[int] = None, args=None, QClass=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = GroupQLinear.from_float(float_attention.q_proj, args, QClass=QClass)
        self.k_proj = GroupQLinear.from_float(float_attention.k_proj, args, QClass=QClass)
        self.v_proj = GroupQLinear.from_float(float_attention.v_proj, args, QClass=QClass)
        self.o_proj = GroupQLinear.from_float(float_attention.o_proj, args, QClass=QClass)
        # self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        # self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        # self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.fake_quant = args.fake_quant

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        if not self.fake_quant:
            q_hidden_states = QuantTensor(hidden_states)
            query_states = self.q_proj(q_hidden_states)
            key_states = self.k_proj(q_hidden_states)
            value_states = self.v_proj(q_hidden_states)

            query_states = query_states.dequantize().view(hidden_shape).transpose(1, 2)
            key_states = key_states.dequantize().view(hidden_shape).transpose(1, 2)
            value_states = value_states.dequantize().view(hidden_shape).transpose(1, 2)
        else:
            query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
            value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=getattr(self.config, "sliding_window", None),  # main diff with Llama
            **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()

        if not self.fake_quant:
            attn_output = QuantTensor(attn_output)
            attn_output = self.o_proj(attn_output)
            return attn_output.dequantize(), attn_weights
        else:
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights

MISTRAL_ATTENTION_CLASSES = {
    "eager": QuantMistralAttention,
}
