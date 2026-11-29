import os
import importlib
import torch
import torch_npu  # noqa: F401
from VQquant.VectorQuant import vector_quant_npu as VectorQuant

_REGISTRY_ADAPTER_LOADED = False
_DIRECT_EXTENSION = None


def _load_direct_extension():
    global _DIRECT_EXTENSION
    if _DIRECT_EXTENSION is None:
        _DIRECT_EXTENSION = importlib.import_module(
            "custom_op.quant_group_matmul_direct_reference.KernelLaunch."
            "python_api.quant_group_matmul_ext"
        )
    return _DIRECT_EXTENSION


def _load_registry_adapter() -> bool:
    """Load the verified ACLNN/Registry adapter, with an explicit direct fallback."""
    global _REGISTRY_ADAPTER_LOADED
    if os.environ.get("VQSMOOTH_USE_DIRECT_OP", "0").lower() in ("1", "true", "yes", "on"):
        return False
    if _REGISTRY_ADAPTER_LOADED:
        return True
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    adapter = os.environ.get(
        "VQSMOOTH_QUANT_MATMUL_REGISTRY_LIB",
        os.path.join(
            project_root, "custom_op", "quant_group_matmul", "torch_adapter",
            "build", "libquant_group_matmul_torch_adapter.so",
        ),
    )
    if not os.path.isfile(adapter):
        return False
    try:
        torch.ops.load_library(adapter)
    except (OSError, RuntimeError):
        return False
    _REGISTRY_ADAPTER_LOADED = True
    return True


def quant_group_matmul_forward(x, weight, scale, token_scale, block_dim=8, parall_num=4):
    if _load_registry_adapter():
        return torch.ops.vqsmooth_ops.quant_group_matmul(
            x, weight, scale, token_scale, block_dim, parall_num
        )
    return _load_direct_extension().forward(
        x, weight, scale, token_scale, block_dim, parall_num
    )


def quant_group_matmul_forward_int8(
    x, weight, scale, token_scale, bias=None, block_dim=8, parall_num=4
):
    if _load_registry_adapter():
        out = torch.ops.vqsmooth_ops.quant_group_matmul_int8(
            x,
            weight,
            scale.to(torch.bfloat16).contiguous(),
            token_scale.to(torch.bfloat16).contiguous(),
            block_dim,
            parall_num,
        )
        if bias is not None and bias.numel() > 0:
            out = (
                out.to(torch.int16)
                .add(bias.to(torch.int16).view(1, -1))
                .clamp(-128, 127)
                .to(torch.int8)
            )
        return out
    direct = _load_direct_extension()
    if bias is None:
        bias = torch.empty(0, dtype=torch.int8, device=x.device)
    return direct.forward_int8(
        x, weight, scale, token_scale, bias, block_dim, parall_num
    )


def vq_fused_quant_matmul_forward(
    x, indices, codebook, weight_scale, weight_scale_quant, token_scale, block_dim=20
):
    if _load_registry_adapter():
        return torch.ops.vqsmooth_ops.vq_fused_quant_matmul(
            x, indices, codebook, weight_scale, weight_scale_quant, token_scale, block_dim
        )
    return _load_direct_extension().vq_fused_forward(
        x, indices, codebook, weight_scale, weight_scale_quant, token_scale, block_dim
    )


def vq_fused_uses_fp16_acc():
    return False if _load_registry_adapter() else _load_direct_extension().uses_fp16_acc()


def vq_fused_uses_aiv_gemv():
    if _load_registry_adapter():
        return True
    direct = _load_direct_extension()
    return direct.uses_aiv_gemv() if hasattr(direct, "uses_aiv_gemv") else False

def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    if v is None:
        return default
    try:
        return int(v)
    except ValueError:
        return default

def _choose_groupmatmul_launch_config(m: int, n: int, k: int):
    if "VQSMOOTH_GROUPMATMUL_BLOCK_DIM" in os.environ:
        block_dim = _env_int("VQSMOOTH_GROUPMATMUL_BLOCK_DIM", 8)
    else:
        if m <= 64:
            block_dim = 4
        elif m <= 256:
            block_dim = 8
        else:
            # The production target is 910B3 (20 Cube cores).  For prefill
            # shapes, leaving four Cube cores idle costs about 15-18% in the
            # custom group-matmul kernel.  Small-M cases retain fewer cores to
            # avoid turning launch/synchronization overhead into the bottleneck.
            block_dim = 20

    if "VQSMOOTH_GROUPMATMUL_PARALL_NUM" in os.environ:
        parall_num = _env_int("VQSMOOTH_GROUPMATMUL_PARALL_NUM", 4)
    else:
        # Keep this conservative: larger M benefits more from pipelining, while
        # small-N shapes tend to be launch/sync bound and prefer shallower depth.
        if m <= 64 or n <= 1024:
            parall_num = 2
        elif m >= 512 or k >= 8192:
            parall_num = 8
        else:
            parall_num = 4

    return block_dim, parall_num

@torch.no_grad()
def forward_weight_quant_int8_custom(module, x_quant, weight_scales, weight_nz, bias=None):
    bsz, seqlen, hidden = x_quant.activation.shape
    bt = bsz * seqlen
    x2d = x_quant.activation.reshape(bt, hidden).to(torch.int8)
    # The custom kernel consumes FP32 scales.  Avoid BF16 -> FP32 round trips
    # in the C++ adapter, and materialize the immutable weight-scale view only
    # once per module/device.  This cache does not contain decoded VQ weights.
    pertoken_scale = x_quant.scales.reshape(bt).to(torch.float32).contiguous()
    scale_key = ("custom_weight_scales_fp32", weight_scales.device)
    weight_scales_fp32 = module._weight_quant_runtime_cache.get(scale_key)
    if weight_scales_fp32 is None:
        weight_scales_fp32 = weight_scales.to(torch.float32).contiguous()
        module._weight_quant_runtime_cache[scale_key] = weight_scales_fp32
    expected_shape = (module.out_features // 32, hidden // 16, 16, 32)
    if weight_nz.dtype != torch.int8 or tuple(weight_nz.shape) != expected_shape:
        raise ValueError(
            "Expected direct-NZ int8 weight with shape "
            f"{expected_shape}, got dtype={weight_nz.dtype}, shape={tuple(weight_nz.shape)}"
        )
    block_dim, parall_num = _choose_groupmatmul_launch_config(
        bt, weight_scales.numel(), hidden
    )
    out = quant_group_matmul_forward(
        x2d,
        weight_nz,
        weight_scales_fp32,
        pertoken_scale,
        block_dim,
        parall_num,
    )
    if bias is not None:
        out = out + bias.to(out.dtype).view(1, -1)

    return out.view(bsz, seqlen, -1)

@torch.no_grad()
def forward_weight_quant_int8_fallback_fast(module, x_quant, weight_scales, weight):
    bsz, seqlen, hidden = x_quant.activation.shape
    bt = bsz * seqlen

    x2d = x_quant.activation.reshape(bt, hidden)
    pertoken_scale = x_quant.scales.reshape(bt).to(torch.float32)
    expected_shape = (module.out_features, hidden)
    if weight.dim() != 2 or tuple(weight.shape) != expected_shape:
        raise ValueError(
            "Expected decoded Linear weight in [out_features, in_features] layout, got "
            f"{tuple(weight.shape)}; expected {expected_shape}"
        )
    weight_t = weight.transpose(0, 1).contiguous()
    y2d = torch_npu.npu_quant_matmul(
        x2d,
        weight_t,
        weight_scales,
        pertoken_scale=pertoken_scale,
        bias=None,
        output_dtype=torch.bfloat16
    )
    # Pure fallback path: do not depend on custom op or torch_npu quant op.
    # y2d = torch.matmul(x2d.to(torch.bfloat16), runtime["weight_rhs_bf16"])
    # y2d.mul_(pertoken_scale.view(bt, 1).to(torch.bfloat16))
    # y2d.mul_(runtime["weight_scales_1d"].view(1, -1))
    # if runtime["bias_1d"] is not None:
    #     y2d.add_(runtime["bias_1d"])
    return y2d.view(bsz, seqlen, -1)


@torch.no_grad()
def forward_vq_fused_quant_int8(module, x_quant, weight_scales):
    """Correctness-first fused VQ lookup + W8A8 matmul path.

    This path consumes compressed [N,G] indices directly and never creates a
    persistent dense [N,K] weight tensor. N is partitioned across MIX cores.
    """
    bsz, seqlen, hidden = x_quant.activation.shape
    if hidden != module.in_features:
        raise ValueError(f"Expected input K={module.in_features}, got {hidden}")
    x2d = x_quant.activation.reshape(-1, hidden).contiguous()
    indices = module.weight_indices.to(device=x2d.device).contiguous()
    codebook = module.weight_codebook.to(device=x2d.device).contiguous()
    weight_scales = weight_scales.to(device=x2d.device, dtype=torch.bfloat16).contiguous()
    fp16_acc = vq_fused_uses_fp16_acc() and x2d.shape[0] == 1
    scale_key = ("vq_fused_weight_scale_quant", x2d.device)
    weight_scale_quant = module._weight_quant_runtime_cache.get(scale_key)
    if fp16_acc and weight_scale_quant is None:
        # 910B Fixpipe FP16 dequant consumes Huawei's packed uint64 scale ABI.
        # Generate it once per immutable Linear/device, never in the timed
        # forward hot path. torch_npu exposes the tensor as signed int64 but
        # hardware treats the payload bits as uint64.
        weight_scale_quant = torch_npu.npu_trans_quant_param(
            weight_scales.to(torch.float32)
        ).contiguous()
        module._weight_quant_runtime_cache[scale_key] = weight_scale_quant
    elif not fp16_acc:
        # The default int32 kernel keeps its established BF16 epilogue and
        # ignores this ABI slot. Avoid launching an unnecessary conversion op.
        weight_scale_quant = weight_scales
    token_scales = x_quant.scales.reshape(-1).to(torch.bfloat16).contiguous()
    block_dim = _env_int("VQSMOOTH_VQ_FUSED_BLOCK_DIM", 20)
    aic_direct_dataflow = os.environ.get("VQ_FUSED_AIC_DIRECT_DATAFLOW") is not None
    direct_dataflow = (
        os.environ.get("VQ_FUSED_DIRECT_DATAFLOW") is not None
        or aic_direct_dataflow
    )
    direct_native_n4096 = os.environ.get("VQ_FUSED_DIRECT_NATIVE_N4096") is not None
    fp16_acc = vq_fused_uses_fp16_acc() and x2d.shape[0] == 1
    compact_blocks = os.environ.get("VQ_FUSED_EXPERIMENTAL_COMPACT_BLOCKS") is not None
    decode_chunk_n = (
        16384 if vq_fused_uses_aiv_gemv()
        else 4096 if aic_direct_dataflow or (direct_dataflow and direct_native_n4096)
        else 2048 if (direct_dataflow or (fp16_acc and not compact_blocks))
        else 4096
    )
    if x2d.shape[0] == 1 and indices.shape[0] > decode_chunk_n:
        # Reinitialize Matmul/KFC state between large-N decode slices. The
        # current single-launch multi-chunk path is precision-safe only up to
        # N=4096; all LLaMA dimensions are 16-aligned, so no padding is needed.
        parts = []
        for start in range(0, indices.shape[0], decode_chunk_n):
            end = min(start + decode_chunk_n, indices.shape[0])
            parts.append(vq_fused_quant_matmul_forward(
                x2d, indices[start:end], codebook, weight_scales[start:end],
                weight_scale_quant[start:end], token_scales, block_dim
            ))
        y2d = torch.cat(parts, dim=1)
    else:
        y2d = vq_fused_quant_matmul_forward(
            x2d, indices, codebook, weight_scales, weight_scale_quant,
            token_scales, block_dim
        )
    y = y2d.view(bsz, seqlen, module.out_features)
    if module.bias is not None:
        y = y + module.bias.to(device=y.device, dtype=y.dtype).view(1, 1, -1)
    # The fused op may accumulate/return FP32.  OPT's residual and LayerNorm
    # parameters are BF16, so forwarding FP32 into the next decoder block
    # violates aclnnLayerNorm's same-dtype contract.  This is an output
    # epilogue conversion only; the fused W8A8 matmul remains unchanged.
    return y.to(dtype=weight_scales.dtype)
