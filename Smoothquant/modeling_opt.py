"""Quantized building blocks for Hugging Face OPT causal language models."""

import torch
from torch import nn

from Smoothquant.group_quant import QuantTensor, quantize_linears_in_parallel


class QuantOPTAttention(nn.Module):
    """Drop-in replacement for ``transformers.OPTAttention``.

    OPT-6.7B uses regular multi-head attention (no RoPE and no GQA).  The
    projection layers are quantized while the score/softmax/cache path remains
    in the model dtype, matching the division used by ``QuantLlamaAttention``.
    """

    def __init__(self, float_attention, args, QClass=None):
        super().__init__()
        self.embed_dim = float_attention.embed_dim
        self.num_heads = float_attention.num_heads
        self.dropout = float_attention.dropout
        self.head_dim = float_attention.head_dim
        self.scaling = float_attention.scaling
        self.layer_idx = getattr(float_attention, "layer_idx", None)
        # Transformers versions differ: some expose ``is_decoder`` on the
        # attention module, while OPT decoder attention only carries this
        # semantic through its parent/config.  QuantOPTAttention is installed
        # exclusively on decoder self-attention, so True is the safe fallback.
        self.is_decoder = getattr(float_attention, "is_decoder", True)
        self.fake_quant = args.fake_quant

        target_device = float_attention.q_proj.weight.device
        if args.vq_devices and not args.eval_only:
            devices = [d.strip() for d in args.vq_devices.split(",") if d.strip()]
        else:
            devices = [str(target_device)]
        quantized = quantize_linears_in_parallel(
            [
                ("q_proj", float_attention.q_proj),
                ("k_proj", float_attention.k_proj),
                ("v_proj", float_attention.v_proj),
                ("out_proj", float_attention.out_proj),
            ],
            args,
            QClass=QClass,
            quant_devices=devices,
            target_device=target_device,
        )
        self.q_proj = quantized["q_proj"]
        self.k_proj = quantized["k_proj"]
        self.v_proj = quantized["v_proj"]
        self.out_proj = quantized["out_proj"]

    def _shape(self, tensor, seq_len, bsz):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def _project(self, projection, hidden_states):
        if self.fake_quant:
            return projection(hidden_states)
        # Q/K/V consume the same activation in self-attention.  Accepting an
        # already quantized input lets the caller share one dynamic A8
        # quantization (amax/div/round/cast) rather than repeating it for all
        # three projections.
        x_quant = (
            hidden_states if isinstance(hidden_states, QuantTensor)
            else QuantTensor(hidden_states)
        )
        return projection(x_quant, return_quant_tensor=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        key_value_states=None,
        past_key_values=None,
        past_key_value=None,
        attention_mask=None,
        layer_head_mask=None,
        output_attentions=False,
        **kwargs,
    ):
        # Transformers >= 5 passes a mutable Cache as ``past_key_values`` and
        # expects OPTAttention to return exactly (attn_output, attn_weights).
        # Keep the tuple fallback for older callers, but never return a third
        # legacy cache element to the current OPTDecoderLayer.
        del kwargs
        bsz, tgt_len, _ = hidden_states.size()
        is_cross_attention = key_value_states is not None

        projection_input = (
            hidden_states if self.fake_quant else QuantTensor(hidden_states)
        )
        query_states = self._project(self.q_proj, projection_input) * self.scaling

        cache = past_key_values if past_key_values is not None else past_key_value
        if is_cross_attention and cache is not None:
            key_states, value_states = cache
        elif is_cross_attention:
            key_value_projection_input = (
                key_value_states if self.fake_quant else QuantTensor(key_value_states)
            )
            key_states = self._shape(
                self._project(self.k_proj, key_value_projection_input), -1, bsz
            )
            value_states = self._shape(
                self._project(self.v_proj, key_value_projection_input), -1, bsz
            )
        else:
            key_states = self._shape(self._project(self.k_proj, projection_input), -1, bsz)
            value_states = self._shape(self._project(self.v_proj, projection_input), -1, bsz)
            if cache is not None:
                if hasattr(cache, "update"):
                    key_states, value_states = cache.update(
                        key_states, value_states, self.layer_idx
                    )
                else:
                    key_states = torch.cat([cache[0], key_states], dim=2)
                    value_states = torch.cat([cache[1], value_states], dim=2)

        query_states = self._shape(query_states, tgt_len, bsz).view(
            bsz * self.num_heads, tgt_len, self.head_dim
        )
        src_len = key_states.size(2)
        key_states = key_states.view(bsz * self.num_heads, src_len, self.head_dim)
        value_states = value_states.view(bsz * self.num_heads, src_len, self.head_dim)

        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))
        expected_shape = (bsz * self.num_heads, tgt_len, src_len)
        if attn_weights.size() != expected_shape:
            raise ValueError(
                f"Attention weights should have shape {expected_shape}, got {attn_weights.size()}"
            )

        if attention_mask is not None:
            mask_shape = (bsz, 1, tgt_len, src_len)
            if attention_mask.size() != mask_shape:
                raise ValueError(
                    f"Attention mask should have shape {mask_shape}, got {attention_mask.size()}"
                )
            attn_weights = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            attn_weights = attn_weights + attention_mask
            attn_weights = attn_weights.view(*expected_shape)

        if attn_weights.dtype == torch.float16:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(torch.float16)
        else:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)

        attn_weights_reshaped = None
        if output_attentions:
            attn_weights_reshaped = attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
            # Preserve gradients through the value path as the HF implementation does.
            attn_weights = attn_weights_reshaped.view(*expected_shape)

        if layer_head_mask is not None:
            if layer_head_mask.size() != (self.num_heads,):
                raise ValueError(
                    f"Head mask should have shape {(self.num_heads,)}, got {layer_head_mask.size()}"
                )
            attn_weights = layer_head_mask.view(1, -1, 1, 1) * attn_weights.view(
                bsz, self.num_heads, tgt_len, src_len
            )
            attn_weights = attn_weights.view(*expected_shape)

        attn_probs = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        attn_output = torch.bmm(attn_probs, value_states)
        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2).reshape(bsz, tgt_len, self.embed_dim)

        if self.fake_quant:
            attn_output = self.out_proj(attn_output)
        else:
            attn_output = self.out_proj(
                QuantTensor(attn_output), return_quant_tensor=False
            )
        return attn_output, attn_weights_reshaped
