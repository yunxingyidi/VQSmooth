import ctypes
import sys, os
sys.path.append(os.path.dirname(__file__))
from concurrent.futures import ThreadPoolExecutor


_CUSTOM_OPAPI_HANDLES = []


def _configure_vq_dequant_opp_before_npu_init():
    """Register all installed VQSmooth custom OPPs before the first NPU API call."""
    ascend_home = os.environ.get("ASCEND_HOME_PATH")
    if not ascend_home:
        return
    current = [p for p in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(":") if p]
    vendors = [
        os.path.join(ascend_home, "opp", "vendors", "vq_dequant_custom"),
        os.path.join(ascend_home, "opp", "vendors", "quant_group_matmul_custom"),
    ]
    additions = [p for p in vendors if os.path.isdir(p) and p not in current]
    if additions:
        # Respect an explicitly selected development/snapshot OPP.  The
        # installed package is a fallback and must not silently shadow it.
        os.environ["ASCEND_CUSTOM_OPP_PATH"] = ":".join([*current, *additions])

    # Both independently generated Registry packages use the default SONAME
    # ``libcust_opapi.so``. If CANN initializes the NPU first, the dynamic
    # loader keeps only the first vendor's library and the second torch adapter
    # fails with an undefined ACLNN symbol. Load both absolute paths globally
    # before the first NPU API call so their disjoint ACLNN symbols coexist.
    mode = ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NODELETE", 0)
    core_libs = [
        os.path.join(ascend_home, "lib64", "libopapi.so"),
        os.path.join(ascend_home, "lib64", "libnnopbase.so"),
    ]
    vendor_libs = [
        os.path.join(p, "op_api", "lib", "libcust_opapi.so")
        for p in vendors
    ]
    for path in [*core_libs, *vendor_libs]:
        if os.path.isfile(path):
            _CUSTOM_OPAPI_HANDLES.append(ctypes.CDLL(path, mode=mode))


_configure_vq_dequant_opp_before_npu_init()

import torch
import torch_npu
from torch import nn
import re
from dataclasses import dataclass
from Smoothquant.GroupQuant.group_quant_npu import (
    fake_quantize_activation_per_token,
    group_dequantize,
    group_quantize,
    group_quantize_dequantize,
)
from VQquant.smooth_vq import SmoothVQ
from VQquant.vector_quant import VectorQuantizer
from Smoothquant.fused_quant_linear import (
    forward_weight_quant_int8_custom,
    forward_weight_quant_int8_fallback_fast,
    forward_vq_fused_quant_int8,
)

_VQ_DEQUANT_OP_LOADED = False
_VQ_DEQUANT_TILING_HANDLE = None


def _quantize_log(*args):
    """Optional structural-conversion log; disabled on benchmark hot paths."""
    if os.environ.get("VQSMOOTH_QUANTIZE_VERBOSE", "0").lower() in (
        "1", "true", "yes", "on"
    ):
        print(*args)


def _load_vq_dequant_op():
    """Load the custom AscendC VQ dequant operator on first use."""
    global _VQ_DEQUANT_OP_LOADED, _VQ_DEQUANT_TILING_HANDLE
    if _VQ_DEQUANT_OP_LOADED:
        return

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    adapter_path = _env_str(
        "VQSMOOTH_VQ_DEQUANT_LIB",
        os.path.join(
            project_root,
            "custom_op",
            "vq_dequant",
            "torch_adapter",
            "build",
            "libtorch_adapter.so",
        ),
    )
    if not os.path.isfile(adapter_path):
        raise RuntimeError(
            f"VQ dequant PyTorch adapter was not found: {adapter_path}. "
            "Build custom_op/vq_dequant and its torch_adapter first, or set "
            "VQSMOOTH_VQ_DEQUANT_LIB."
        )

    tiling_override = _env_str("VQSMOOTH_VQ_DEQUANT_TILING_LIB", "")
    ascend_home = _env_str("ASCEND_HOME_PATH", "")
    tiling_relpath = os.path.join(
        "opp", "vendors", "vq_dequant_custom", "op_impl", "ai_core", "tbe",
        "op_tiling", "lib", "linux", "aarch64", "libcust_opmaster_rt2.0.so",
    )
    tiling_candidates = [
        tiling_override,
        os.path.join(project_root, "custom_op", "vq_dequant", "build", "op_host",
                     "libcust_opmaster_rt2.0.so"),
        os.path.join(ascend_home, tiling_relpath) if ascend_home else "",
    ]
    tiling_path = next((p for p in tiling_candidates if p and os.path.isfile(p)), None)
    if tiling_path is None:
        raise RuntimeError(
            "VQ dequant tiling library was not found. Install vq_dequant_custom, "
            "build custom_op/vq_dequant, or set VQSMOOTH_VQ_DEQUANT_TILING_LIB. "
            f"Checked: {[p for p in tiling_candidates if p]}"
        )
    # Keep the handle alive for the process lifetime. The CANN registry stores
    # callbacks implemented by this SO; dlclose would leave invalid callbacks.
    dlopen_mode = ctypes.RTLD_GLOBAL | getattr(os, "RTLD_NODELETE", 0)
    _VQ_DEQUANT_TILING_HANDLE = ctypes.CDLL(tiling_path, mode=dlopen_mode)

    torch.ops.load_library(adapter_path)
    _VQ_DEQUANT_OP_LOADED = True

def _env_str(name: str, default: str) -> str:
    v = os.environ.get(name)
    if v is None:
        return default
    return str(v).strip()

@torch.no_grad()
def quantize_weight_per_channel_absmax(t, n_bits=8):
    scales = t.abs().max(dim=-1, keepdim=True)[0]
    q_max = 2 ** (n_bits - 1) - 1
    scales.clamp_(min=1e-5).div_(q_max)
    t_q = (t / scales).round().clamp(-q_max, q_max)
    return t_q, scales

@torch.no_grad()
def dequantize_weight_per_channel_absmax(t_q, scales):
    if scales.dim() == 1:
        if t_q.shape[0] == scales.numel():
            scales = scales.unsqueeze(-1)
        elif t_q.shape[-1] == scales.numel():
            scales = scales.unsqueeze(0)
    return t_q.to(dtype=torch.bfloat16) * scales

# @torch.no_grad()
# def quantize_activation_per_token_absmax(
#     t: torch.Tensor,
#     n_bits: int = 8,
#     residual_group: int = 32,
#     residual_bits: int = 4,
# ):
#     return group_quantize_dequantize(
#         t,
#         n_bits=n_bits,
#         residual_group=residual_group,
#         residual_bits=residual_bits,
#         output_dtype=torch.bfloat16,
#     )

@dataclass
class QuantTensor:
    """Per-token INT8 activations with optional reuse across read-only consumers."""

    def __init__(self, x, *, reuse_dequantized=False):
        if x.ndim != 3:
            raise ValueError("QuantTensor expects [batch, sequence, hidden]")
        self._reuse_dequantized = reuse_dequantized
        self.quantize(x)

    def quantize(self, x, n_bits=8):
        if (x.shape[-1] in (4096, 11008) and x.numel() > 0 and n_bits == 8
                and x.device.type == "npu" and x.dtype == torch.bfloat16 and x.is_contiguous()):
            from custom_op.vq_lut import quant_token
            self.activation, self.scales, self._dequantized = quant_token(x)
            return
        q_max = 2 ** (n_bits - 1) - 1
        self.scales = x.abs().amax(dim=-1, keepdim=True)  # [B, T, 1]
        self.scales.clamp_(min=1e-5).div_(q_max)
        self.activation = (x / self.scales).round().clamp(-q_max, q_max).to(torch.int8)
        self._dequantized = None

    def dequantize(self):
        if self._dequantized is not None:
            return self._dequantized
        value = self.activation.to(torch.bfloat16) * self.scales
        if self._reuse_dequantized:
            self._dequantized = value
        return value


class DenseW8A8Linear(nn.Module):
    """Dense per-output-channel W8 + per-token A8 linear for Ascend NPU."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_q",
            torch.zeros(out_features, in_features, dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scales",
            torch.ones(out_features, dtype=torch.bfloat16),
        )
        self.register_buffer(
            "bias",
            torch.zeros(out_features, dtype=torch.bfloat16) if bias else None,
        )

    @torch.no_grad()
    def forward(self, x, return_quant_tensor=True):
        input_was_2d = not isinstance(x, QuantTensor) and x.dim() == 2
        if input_was_2d:
            x = x.unsqueeze(0)
        x_quant = x if isinstance(x, QuantTensor) else QuantTensor(x)
        bsz, seqlen, hidden = x_quant.activation.shape
        if hidden != self.in_features:
            raise ValueError(
                f"DenseW8A8Linear expected input K={self.in_features}, got {hidden}"
            )

        # x2d = x_quant.activation.reshape(-1, hidden).contiguous()
        x_float = x_quant.dequantize()
        x2d = x_float.reshape(-1, hidden).contiguous()
        # weight_t = self.weight_q.transpose(0, 1).contiguous()
        weight_float = (
            self.weight_q.to(torch.bfloat16)
            *
            self.weight_scales[:, None]
        )
        # y2d = torch_npu.npu_quant_matmul(
        #     x2d,
        #     weight_t,
        #     self.weight_scales,
        #     pertoken_scale=x_quant.scales.reshape(-1).to(torch.float32),
        #     bias=self.bias,
        #     output_dtype=torch.bfloat16,
        # # )
        # y = y2d.view(bsz, seqlen, self.out_features)
        y2d = torch.functional.F.linear(x2d, weight_float, self.bias)
        y = y2d.view(bsz, seqlen, self.out_features)
        if input_was_2d:
            y = y.squeeze(0)
        if getattr(self, "skip_output_quant", False):
            return_quant_tensor = False
        return QuantTensor(y) if return_quant_tensor else y

    @classmethod
    @torch.no_grad()
    def from_float(cls, module, args, **_kwargs):
        if not isinstance(module, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(module)}")

        target_device = module.weight.device
        quantized = cls(
            module.in_features,
            module.out_features,
            bias=module.bias is not None,
        ).to(target_device)

        if not args.eval_only:
            weight_q, weight_scales = quantize_weight_per_channel_absmax(
                module.weight.detach().float()
            )
            quantized.weight_q.copy_(weight_q.to(target_device, torch.int8))
            quantized.weight_scales.copy_(
                weight_scales.squeeze(-1).to(target_device, torch.bfloat16)
            )
            if module.bias is not None:
                quantized.bias.copy_(module.bias.detach().to(target_device, torch.bfloat16))

        return quantized
        
class GroupQLinear(nn.Module):
    _version = 2  # v2 stores compressed VQ indices as [N, G]

    def __init__(
        self,
        in_features,
        out_features,
        n_groups,
        codebook_width,
        bias=True,
        fake_quant=False,
        weight_quant=True
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.n_groups = n_groups
        self.weight = None
        self.codebook_width = codebook_width
        self._decoded_weight_cache = {}
        self._weight_quant_runtime_cache = {}

        self.fake_quant = fake_quant
        self.skip_output_quant = False
        self.weight_quant = weight_quant

        self.register_buffer(
                "weight_indices",
                torch.zeros(
                    self.out_features,
                    self.n_groups,
                    dtype=torch.uint8,
                    requires_grad=False,
                ),
            )
        
        if weight_quant:
            self.register_buffer(
                "weight_scales",
                torch.randn(
                    self.out_features,
                    dtype=torch.bfloat16,
                    requires_grad=False,
                ),
            )

            self.register_buffer(
                "weight_codebook",
                torch.zeros(
                    2 ** self.codebook_width,
                    self.in_features,
                    dtype=torch.int8,
                    requires_grad=False,
                ),
            )
        else:
            self.register_buffer(
                "weight_codebook",
                torch.zeros(
                    2 ** self.codebook_width,
                    self.in_features,
                    dtype=torch.bfloat16,
                    requires_grad=False,
                ),
            )
            
        if bias:
            self.register_buffer(
                "bias",
                torch.zeros(
                    (1, self.out_features), dtype=torch.bfloat16, requires_grad=False
                ),
            )
        else:
            self.register_buffer("bias", None)

    def to(self, *args, **kwargs):
        self._decoded_weight_cache = {}
        self._weight_quant_runtime_cache = {}
        super(GroupQLinear, self).to(*args, **kwargs)
        return self

    def _row_major_indices(self):
        indices = self.weight_indices
        if indices.ndim == 3:
            return indices.transpose(0, 1).reshape(self.out_features, self.n_groups)
        return indices

    def _save_to_state_dict(self, destination, prefix, keep_vars):
        super()._save_to_state_dict(destination, prefix, keep_vars)
        if self.weight_indices.ndim == 3:
            destination[prefix + "weight_indices"] = self._row_major_indices()

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs
    ):
        # Older checkpoints store compressed indices as [G, N]. Convert once
        # while loading; the runtime representation is [N, G].
        key = prefix + "weight_indices"
        value = state_dict.get(key)
        checkpoint_version = local_metadata.get("version", 1)
        if (
            checkpoint_version < 2
            and value is not None
            and tuple(value.shape) == (self.n_groups, self.out_features)
        ):
            state_dict[key] = value.transpose(0, 1).contiguous()
        if (self.weight_indices.ndim == 3 and key in state_dict
                and tuple(state_dict[key].shape) == (self.out_features, self.n_groups)):
            from custom_op.vq_lut import pack_split_k_indices

            state_dict[key] = pack_split_k_indices(state_dict[key])
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs
        )
        self._decoded_weight_cache = {}
        self._weight_quant_runtime_cache = {}

    @torch.no_grad()
    def _decode_weight_q(self, device):
        if self.weight is not None:
            return self.weight.to(device=device, dtype=torch.bfloat16)
        device = torch.device(device)
        # Throughput mode trades the VQ memory saving at runtime for Cube
        # MatMul throughput: decode each immutable INT8 matrix once and retain
        # it on the execution device.  Keep this restricted to the explicit
        # backend so vq-fused/npu preserve their existing memory behavior.
        cache_decoded = self.weight_quant and _env_str("VQSMOOTH_WQ_BACKEND", "npu").lower() == "vq-throughput"
        cache_key = ("decoded_weight_q", str(device))
        if cache_decoded:
            cached = self._decoded_weight_cache.get(cache_key)
            if cached is not None:
                return cached
        if self.weight_indices.ndim == 3 and device.type == "npu":
            from custom_op.vq_lut import dequant_packed

            weight_q = dequant_packed(self.weight_indices.to(device), self.weight_codebook.to(device).contiguous())
        else:
            _load_vq_dequant_op()
            indices = self._row_major_indices().to(device=device).contiguous()
            codebook = self.weight_codebook.to(device=device).contiguous()
            weight_q = torch.ops.vq_dequant.forward(indices, codebook)
        if cache_decoded:
            self._decoded_weight_cache[cache_key] = weight_q
        return weight_q

    @torch.no_grad()
    def _decode_weight_q_nz(self, device):
        if self.weight is not None:
            raise RuntimeError(
                "The custom backend's direct-NZ path requires compressed VQ "
                "indices/codebook; a legacy dense self.weight is not supported."
            )
        device = torch.device(device)
        _load_vq_dequant_op()
        indices = self._row_major_indices().to(device=device).contiguous()
        codebook = self.weight_codebook.to(device=device).contiguous()
        return torch.ops.vq_dequant.forward_nz(indices, codebook)

    @torch.no_grad()
    def forward(self, x, return_quant_tensor=True):
        input_was_2d = not isinstance(x, QuantTensor) and x.dim() == 2
        if input_was_2d:
            x = x.unsqueeze(0)
        if not self.fake_quant:
            if self.weight_quant:
                x_quant = x if isinstance(x, QuantTensor) else QuantTensor(x)
                # Choose explicit backend to avoid hidden fallback durztring debugging.
                backend = _env_str("VQSMOOTH_WQ_BACKEND", "npu").lower()
                if backend == "vq-fused":
                    # The Registry fused kernel currently requires x=[1, K],
                    # so it is a decode-only path.  For prefill, use the
                    # safe native W8A8 fallback; the custom M>=128 path has a
                    # known device-side bounds failure.
                    if x_quant.activation.numel() // self.in_features == 1:
                        y = forward_vq_fused_quant_int8(
                            self, x_quant, self.weight_scales
                        )
                    else:
                        weight_q = self._decode_weight_q(x_quant.activation.device)
                        y = forward_weight_quant_int8_fallback_fast(
                            self, x_quant, self.weight_scales, weight_q
                        )
                elif backend == "custom":
                    weight_q_nz = self._decode_weight_q_nz(x_quant.activation.device)
                    y = forward_weight_quant_int8_custom(
                        self, x_quant, self.weight_scales, weight_q_nz,
                        self.bias.squeeze(0) if self.bias is not None else None,
                    )
                elif backend == "npu":
                    weight_q = self._decode_weight_q(x_quant.activation.device)
                    y = forward_weight_quant_int8_fallback_fast(self, x_quant, self.weight_scales, weight_q)
                elif backend == "vq-throughput":
                    weight_q = self._decode_weight_q(x_quant.activation.device)
                    y = forward_weight_quant_int8_fallback_fast(
                        self, x_quant, self.weight_scales, weight_q
                    )
                else:
                    raise ValueError(
                        f"Unsupported VQSMOOTH_WQ_BACKEND={backend}, "
                        "expected vq-fused, custom, npu or vq-throughput"
                    )
            else:
                if isinstance(x, QuantTensor):
                    device = x.activation.device
                    x_dq = x.dequantize()
                else:
                    device = x.device
                    x_dq = x
                bias = self.bias.squeeze(0) if self.bias is not None else None
                if (
                    self.weight is None
                    and self.weight_codebook.dtype == x_dq.dtype == torch.bfloat16
                    and self.codebook_width == 8
                    and self.in_features == 2 * self.n_groups
                    and 0 < self.n_groups <= 16384 and self.n_groups % 32 == 0
                    and self.out_features <= 12288
                    and device.type == "npu" and bias is None
                ):
                    from custom_op.vq_lut import pack_split_k_indices, split_k_gemv

                    if self.weight_indices.ndim == 2:
                        # Keep the registered buffer writable on subsequent checkpoint loads.
                        with torch.inference_mode(False):
                            self.weight_indices = pack_split_k_indices(self.weight_indices)
                    if x_dq.numel() == self.in_features:
                        y = split_k_gemv(
                            x_dq.reshape(-1).contiguous(), self.weight_codebook.contiguous(), self.weight_indices
                        ).reshape(*x_dq.shape[:-1], self.out_features)
                    else:
                        y = torch.nn.functional.linear(x_dq, self._decode_weight_q(device))
                else:
                    weight_q = self._decode_weight_q(device)
                    y = torch.nn.functional.linear(x_dq, weight_q, bias)

            # ACLNN LayerNorm requires its input to have the model dtype. Both
            # custom W8A8 backends may return FP32 accumulators, so normalize
            # the epilogue at the common GroupQLinear exit (prefill and decode).
            if self.weight_quant:
                output_dtype = x.dtype if isinstance(x, torch.Tensor) else x_quant.scales.dtype
                y = y.to(dtype=output_dtype)
            if input_was_2d:
                y = y.squeeze(0)
            if self.skip_output_quant:
                return_quant_tensor = False
            out = QuantTensor(y) if return_quant_tensor else y
            return out
        else:
            d_x = fake_quantize_activation_per_token(x)
            # weight_dq = dequantize_weight_per_channel_absmax(self.weight, self.weight_scales)
            y = torch.functional.F.linear(d_x, self.weight, self.bias)
            y = fake_quantize_activation_per_token(y)
            if input_was_2d:
                y = y.squeeze(0)
            return y

    @staticmethod
    def from_float(
        module, args, QClass, quant_device=None, target_device=None
    ):
        assert isinstance(module, torch.nn.Linear)
        if getattr(args, "quant_method", "vq") == "dense-w8a8":
            return DenseW8A8Linear.from_float(module, args)
        if quant_device is None:
            quant_device = module.weight.device
        if target_device is None:
            target_device = module.weight.device

        quant_device = torch.device(quant_device)
        target_device = torch.device(target_device)
        if quant_device.type == "npu":
            torch.npu.set_device(quant_device)

        # The model is normally placed on --device before quantization. Merely
        # changing the current device does not move module.weight, so all VQ
        # work would otherwise remain on that original device. Materialize a
        # private quantization copy on the assigned device; K-Means++, K-Means
        # updates, and assignments then execute where this task was scheduled.
        quant_weight = None
        quant_layer = None
        if not args.eval_only:
            quant_weight = module.weight.detach().to(
                device=quant_device, dtype=torch.float32, copy=True
            ).contiguous()
            quant_layer = type("QuantizationLayer", (), {})()
            quant_layer.weight = quant_weight
            _quantize_log(
                "VQ device assignment:",
                f"source={module.weight.device}",
                f"quant={quant_device}",
                f"target={target_device}",
                f"shape={tuple(module.weight.shape)}",
            )

        n_groups = int(module.in_features / args.sub_vector)
        new_module = GroupQLinear(
            in_features=module.in_features,
            out_features=module.out_features,
            n_groups= n_groups,
            bias=module.bias is not None,
            fake_quant=args.fake_quant,
            codebook_width=args.codebook_width,
            weight_quant=args.weight_quant
        ).to(quant_device)
        if not args.eval_only:
            if args.weight_quant:
                weight_q, weight_scales = quantize_weight_per_channel_absmax(
                    quant_weight
                )
                new_module.weight_scales.copy_(
                    weight_scales.squeeze(-1).to(
                        device=new_module.weight_scales.device,
                        dtype=new_module.weight_scales.dtype,
                    )
                )

            smoothvq = SmoothVQ(quant_layer)
            smoothvq.quantizer = QClass()
            smoothvq.quantizer.configure(codebook_width=args.codebook_width)
            if args.fake_quant:
                vq_weight = smoothvq.fasterquant(fake_quant=args.fake_quant)
                new_module.weight = vq_weight.to(
                    device=new_module.weight.device,
                    dtype=new_module.weight.dtype,
                )
            else:
                indices, codebook = smoothvq.fasterquant(fake_quant=args.fake_quant)
                new_module.weight_indices.copy_(
                    indices.transpose(0, 1).contiguous().to(
                        device=new_module.weight_indices.device,
                        dtype=new_module.weight_indices.dtype,
                    )
                )
                new_module.weight_codebook.copy_(
                    codebook.to(
                        device=new_module.weight_codebook.device,
                        dtype=new_module.weight_codebook.dtype,
                    )
                )
            smoothvq.free()

        new_module = new_module.to(target_device)
        # new_module.build_group_reduce_matmul_cache(n_groups)

        if module.bias is not None:
            new_module.bias = module.bias.to(target_device)

        return new_module

    def __repr__(self):
        return f"GroupQLinear({self.in_features}, {self.out_features}, bias={self.bias is not None}, act_quant={self.act_quant_name}, output_quant={self.output_quant_name})"


def quantize_llama_like(
    model,
    args
):
    from transformers.models.llama.modeling_llama import (
        LlamaAttention,
        LlamaMLP,
    )
    from transformers.models.mistral.modeling_mistral import (
        MistralAttention,
        MistralMLP,
    )
    from transformers.models.qwen3.modeling_qwen3 import (
        Qwen3Attention,
        Qwen3MLP,
    )
    from modeling_llama import (
        QuantLlamaMLP,
        QuantLlamaAttention,
    )
    from modeling_mistral import (
        QuantMistralMLP,
        QuantMistralAttention,
    )
    from .modeling_qwen3 import (
        QuantQwen3Attention,
        QuantQwen3MLP
    )
    if hasattr(model, "model"):
        base_model = model.model
    elif hasattr(model, "transformer"):
        base_model = model.transformer
    else:
        raise ValueError("Unknown model structure")
    for name, m in base_model.named_modules():
        match = re.search(r"layers\.(\d+)", name)
        if match is None:
            _quantize_log("skip attention:", name)
            continue

        layer_idx = int(match.group(1))
        parent_name = name.rsplit(".", 1)[0]
        child_name = name.split(".")[-1]
        parent = base_model.get_submodule(parent_name)
        QClass = lambda: VectorQuantizer(
            sub_vector=args.sub_vector,
            assignment_chunk_size=args.assignment_chunk_size,
            kmeans_iters=args.kmeans_iters,
            codebook_width=args.codebook_width,
        )
        config = model.config
        if isinstance(m, (LlamaMLP)):
            _quantize_log(parent_name, child_name)
            setattr(parent, child_name, QuantLlamaMLP(m, m.config, args, QClass=QClass))
        if isinstance(m, (LlamaAttention)):
            _quantize_log(parent_name, child_name)
            setattr(parent, child_name, QuantLlamaAttention(m, m.config, layer_idx=layer_idx, args=args, QClass=QClass))
        if isinstance(m, (MistralMLP)):
            _quantize_log(parent_name, child_name)
            setattr(parent, child_name, QuantMistralMLP(m, config, args, QClass=QClass))
        if isinstance(m, (MistralAttention)):
            _quantize_log(parent_name, child_name)
            setattr(parent, child_name, QuantMistralAttention(m, m.config, layer_idx=layer_idx, args=args, QClass=QClass))
        if isinstance(m, (Qwen3MLP)):
            _quantize_log(parent_name, child_name)
            setattr(parent, child_name, QuantQwen3MLP(m, config, args, QClass=QClass))
        if isinstance(m, (Qwen3Attention)):
            _quantize_log(parent_name, child_name)
            setattr(parent, child_name, QuantQwen3Attention(m, m.config, layer_idx=layer_idx, args=args, QClass=QClass))
    return model


def quantize_opt(model, args):
    """Replace OPT attention and decoder MLP projections with GroupQLinear."""
    from transformers.models.opt.modeling_opt import OPTAttention, OPTDecoderLayer
    from Smoothquant.modeling_opt import QuantOPTAttention

    base_model = model.model.decoder if hasattr(model, "model") else model.decoder
    for layer_idx, layer in enumerate(base_model.layers):
        if not isinstance(layer, OPTDecoderLayer):
            continue
        QClass = lambda: VectorQuantizer(
            sub_vector=args.sub_vector,
            assignment_chunk_size=args.assignment_chunk_size,
            kmeans_iters=args.kmeans_iters,
            codebook_width=args.codebook_width,
        )
        if isinstance(layer.self_attn, OPTAttention):
            _quantize_log("model.decoder.layers", layer_idx, "self_attn")
            layer.self_attn = QuantOPTAttention(layer.self_attn, args, QClass=QClass)

        target_device = layer.fc1.weight.device
        if args.vq_devices and not args.eval_only:
            devices = [d.strip() for d in args.vq_devices.split(",") if d.strip()]
        else:
            devices = [str(target_device)]
        quantized = quantize_linears_in_parallel(
            [("fc1", layer.fc1), ("fc2", layer.fc2)],
            args,
            QClass=QClass,
            quant_devices=devices,
            target_device=target_device,
        )
        layer.fc1 = quantized["fc1"]
        layer.fc2 = quantized["fc2"]
        # OPTDecoderLayer owns the activation/residual path and expects tensors,
        # unlike the explicitly chained LLaMA MLP wrapper.
        layer.fc1.skip_output_quant = True
        layer.fc2.skip_output_quant = True
    return model


def quantize_linears_in_parallel(linear_specs, args, QClass, quant_devices, target_device):
    if not quant_devices:
        quant_devices = [str(target_device)]

    devices = [torch.device(device.strip()) for device in quant_devices if device.strip()]
    if not devices:
        devices = [torch.device(target_device)]

    if len(devices) == 1:
        device = devices[0]
        return {
            name: GroupQLinear.from_float(
                module,
                args,
                QClass=QClass,
                quant_device=device,
                target_device=target_device,
            )
            for name, module in linear_specs
        }

    _quantize_log(
        f"Running {str(linear_specs)} VQ on devices: "
        f"{', '.join(str(device) for device in devices)}"
    )
    futures = {}
    results = {}
    with ThreadPoolExecutor(max_workers=min(len(linear_specs), len(devices))) as executor:
        for idx, (name, module) in enumerate(linear_specs):
            device = devices[idx % len(devices)]
            futures[name] = executor.submit(
                GroupQLinear.from_float,
                module,
                args,
                QClass,
                device,
                target_device,
            )
        for name, future in futures.items():
            results[name] = future.result()

    return results

def quantize_model(
    model,
    args
):
    from transformers.models.llama.modeling_llama import LlamaPreTrainedModel
    from transformers.models.mistral.modeling_mistral import MistralPreTrainedModel
    from transformers.models.qwen3.modeling_qwen3 import Qwen3PreTrainedModel
    from transformers.models.opt.modeling_opt import OPTPreTrainedModel

    if isinstance(model, (LlamaPreTrainedModel, MistralPreTrainedModel, Qwen3PreTrainedModel)):
        return quantize_llama_like(
            model,
            args
        )
    elif isinstance(model, OPTPreTrainedModel):
        return quantize_opt(model, args)
    else:
        raise ValueError(f"Unsupported model type: {type(model)}")
