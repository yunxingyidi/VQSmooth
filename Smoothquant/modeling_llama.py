import sys, os
sys.path.append(os.path.dirname(__file__))
import math
import torch
import torch_npu
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import nn
from Smoothquant.group_quant import (
    GroupQLinear,
    QuantTensor,
    quantize_linears_in_parallel,
)
# from fused_kv_attention import fused_quantized_kv_attention
from transformers.models.llama.configuration_llama import LlamaConfig
from transformers.models.llama.modeling_llama import  LlamaRotaryEmbedding, apply_rotary_pos_emb, repeat_kv
from transformers.utils import logging
from typing import Optional, Tuple
from transformers.cache_utils import Cache
from transformers.models.llama.modeling_llama import ACT2FN

logger = logging.get_logger(__name__)


def _use_fused_infer_attention():
    return os.getenv("VQ_FUSED_ATTENTION", "0").strip().lower() in {
        "1", "true", "on", "yes",
    }


class QuantLlamaMLP(nn.Module):
    def __init__(self, float_mlp, config, args, QClass=None):
        super().__init__()
        self.config = config
        self.fake_quant = args.fake_quant
        self.QClass = QClass
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        target_device = float_mlp.gate_proj.weight.device
        if args.vq_devices and not args.eval_only:
            devices = [item.strip() for item in args.vq_devices.split(",") if item.strip()]
        else:
            devices = [str(target_device)]

        quantized = quantize_linears_in_parallel(
            [
                ("gate_proj", float_mlp.gate_proj),
                ("up_proj", float_mlp.up_proj),
                ("down_proj", float_mlp.down_proj),
            ],
            args,
            QClass=QClass,
            quant_devices=devices,
            target_device=target_device,
        )
        self.gate_proj = quantized["gate_proj"]
        self.up_proj = quantized["up_proj"]
        self.down_proj = quantized["down_proj"]

        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        # down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        if not self.fake_quant:
            x_quant = QuantTensor(x, reuse_dequantized=True)
            gate = self.gate_proj(x_quant, return_quant_tensor=False)
            up = self.up_proj(x_quant, return_quant_tensor=False)
            del x_quant
            activation = self.act_fn(gate) * up
            activation = QuantTensor(activation)
            out = self.down_proj(activation, return_quant_tensor=False)
            return out
        else:
            gate_q = self.gate_proj(x)
            up_q = self.up_proj(x)
            hidden = self.act_fn(gate_q) * up_q
            out_q = self.down_proj(hidden)
            return out_q

class QuantLlamaAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""
    def __init__(self, float_attention, config: LlamaConfig, layer_idx: Optional[int] = None, args=None, QClass=None):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        if layer_idx is None:
            logger.warning_once(
                f"Instantiating {self.__class__.__name__} without passing a `layer_idx` is not recommended and will "
                "lead to errors during the forward call if caching is used. Please make sure to provide a `layer_idx` "
                "when creating this class."
            )

        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        # self.rope_theta = config.rope_theta
        self.is_causal = True

        self.q_proj = GroupQLinear.from_float(float_attention.q_proj, args, QClass=QClass)
        self.k_proj = GroupQLinear.from_float(float_attention.k_proj, args, QClass=QClass)
        self.v_proj = GroupQLinear.from_float(float_attention.v_proj, args, QClass=QClass)
        self.o_proj = GroupQLinear.from_float(float_attention.o_proj, args, QClass=QClass)
        self.fake_quant = args.fake_quant

        self.rotary_emb = LlamaRotaryEmbedding(config=self.config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # will become mandatory in v4.46
        past_key_values: Optional[Cache] = None,
        **kwargs,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Tuple[torch.Tensor]]]:
        bsz, q_len, _ = hidden_states.size()

        # if self.config.pretraining_tp > 1:
        #     key_value_slicing = (self.num_key_value_heads * self.head_dim) // self.config.pretraining_tp
        #     query_slices = self.q_proj.weight.split(
        #         (self.num_heads * self.head_dim) // self.config.pretraining_tp, dim=0
        #     )
        #     key_slices = self.k_proj.weight.split(key_value_slicing, dim=0)
        #     value_slices = self.v_proj.weight.split(key_value_slicing, dim=0)

        #     query_states = [F.linear(hidden_states, query_slices[i]) for i in range(self.config.pretraining_tp)]
        #     query_states = torch.cat(query_states, dim=-1)

        #     key_states = [F.linear(hidden_states, key_slices[i]) for i in range(self.config.pretraining_tp)]
        #     key_states = torch.cat(key_states, dim=-1)

        #     value_states = [F.linear(hidden_states, value_slices[i]) for i in range(self.config.pretraining_tp)]
        #     value_states = torch.cat(value_states, dim=-1)

        # else:
        if not self.fake_quant:
            q_hidden_states = QuantTensor(hidden_states, reuse_dequantized=True)
            query_states = self.q_proj(q_hidden_states)
            key_states = self.k_proj(q_hidden_states)
            value_states = self.v_proj(q_hidden_states)
            del q_hidden_states
            query_states = query_states.dequantize()
            key_states = key_states.dequantize()
            value_states = value_states.dequantize()
        else:
            query_states = self.q_proj(hidden_states)
            key_states = self.k_proj(hidden_states)
            value_states = self.v_proj(hidden_states)

        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if position_embeddings is None:
            logger.warning_once(
                "The attention layers in this model are transitioning from computing the RoPE embeddings internally "
                "through `position_ids` (2D tensor with the indexes of the tokens), to using externally computed "
                "`position_embeddings` (Tuple of tensors, containing cos and sin). In v4.46 `position_ids` will be "
                "removed and `position_embeddings` will be mandatory."
            )
            cos, sin = self.rotary_emb(value_states, position_ids)
        else:
            cos, sin = position_embeddings

        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            past_key_value = past_key_values
        if past_key_value is not None:
            cache_kwargs = {
                "sin": sin,
                "cos": cos,
                "cache_position": cache_position,
            }
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )
        use_fused_attention = _use_fused_infer_attention() and not output_attentions
        if use_fused_attention:
            original_attention_dtype = query_states.dtype
            attention_dtype = getattr(self.config, "torch_dtype", torch.bfloat16)
            if attention_dtype not in (torch.float16, torch.bfloat16):
                attention_dtype = torch.bfloat16
            query_states = query_states.to(attention_dtype)
            key_states = key_states.to(attention_dtype)
            value_states = value_states.to(attention_dtype)
            # FIA supports GQA directly, so do not materialize repeated K/V.
            # During decode q_len is one and all cached positions are visible.
            # During prefill pass a boolean upper-triangular mask; True means
            # masked for the NPU attention operator.
            fused_mask = None
            if q_len == 1 and attention_mask is not None and attention_mask.ndim == 4:
                # HF uses True for visible positions. FIA uses True for masked positions.
                fused_mask = (~attention_mask if attention_mask.dtype == torch.bool
                              else attention_mask < 0).contiguous()
            if q_len > 1:
                fused_mask = torch.triu(
                    torch.ones((q_len, key_states.shape[-2]), device=hidden_states.device,
                               dtype=torch.bool),
                    diagonal=1,
                )
                if attention_mask is not None:
                    padding_mask = attention_mask[:, None, None, :].eq(0)
                    fused_mask = fused_mask[None, None, :, :] | padding_mask

            attn_output, _ = torch_npu.npu_fused_infer_attention_score(
                query_states,
                key_states,
                value_states,
                atten_mask=fused_mask,
                num_heads=self.num_heads,
                num_key_value_heads=self.num_key_value_heads,
                input_layout="BNSD",
                scale=1.0 / math.sqrt(self.head_dim),
                pre_tokens=2147483647,
                next_tokens=0 if q_len > 1 else 2147483647,
                sparse_mode=0,
            )
            attn_output = attn_output.to(original_attention_dtype)
            attn_weights = None
        else:
            key_states = repeat_kv(key_states, self.num_key_value_groups)
            value_states = repeat_kv(value_states, self.num_key_value_groups)

            kv_len = key_states.shape[-2]
            causal_mask = self.make_causal_mask(q_len, kv_len, hidden_states.device, hidden_states.dtype)

            if attention_mask is not None:
                if attention_mask.ndim == 2:
                    attention_mask = attention_mask[:, None, None, :].bool()
                if attention_mask.dtype == torch.bool:
                    final_mask = causal_mask.masked_fill(~attention_mask, float('-inf'))
                else:
                    final_mask = causal_mask + attention_mask
            else:
                final_mask = causal_mask

        # attn_output, attn_weights = fused_quantized_kv_attention(
        #     key_states,
        #     key_cache_states,
        #     value_states,
        #     num_key_value_groups=self.num_key_value_groups,
        #     attention_mask=final_mask,
        #     head_dim=self.head_dim,
        #     output_attentions=output_attentions,
        #     training=self.training,
        #     attention_dropout=self.attention_dropout,
        # )

            # Original unfused path kept here for side-by-side debugging.
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
            attn_weights = attn_weights + final_mask

            # softmax
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights = nn.functional.dropout(attn_weights, p=self.attention_dropout, training=self.training)

            attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(bsz, q_len, -1)

        if not self.fake_quant:
            attn_output = QuantTensor(attn_output)
            attn_output = self.o_proj(attn_output)
            return attn_output.dequantize(), attn_weights
            # return attn_output.dequantize(), attn_weights, past_key_value
        else:
            attn_output = self.o_proj(attn_output)
            return attn_output, attn_weights
            # return attn_output, attn_weights, past_key_value

    def make_causal_mask(self, q_len, kv_len, device, dtype):
        mask = torch.full((q_len, kv_len), float('-inf'), device=device, dtype=dtype)
        return torch.triu(mask, diagonal=kv_len - q_len + 1)[None, None]
