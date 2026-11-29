import torch

from . import quant_group_matmul_ext


def quant_matmul(
    x_int8: torch.Tensor,
    weight_nz_int8: torch.Tensor,
    scale_f32: torch.Tensor,
    pertoken_scale_f32: torch.Tensor,
    block_dim: int = 8,
    parall_num: int = 4,
) -> torch.Tensor:
    """
    Single-group quant matmul wrapper built from groupmatmul kernel.
    Expected:
      x_int8: [M, K] int8 on NPU
      weight_nz_int8: NZ-packed int8 weight buffer on NPU
      scale_f32: [N] float32/float16 on NPU (float16 will be upcast internally)
      pertoken_scale_f32: [M] float32/float16 on NPU (float16 will be upcast internally)
    Returns:
      y: [M, N] float16 on NPU
    """
    return quant_group_matmul_ext.forward(
        x_int8, weight_nz_int8, scale_f32, pertoken_scale_f32, block_dim, parall_num
    )


def quant_matmul_int8(
    x_int8: torch.Tensor,
    weight_nz_int8: torch.Tensor,
    scale_f32: torch.Tensor,
    pertoken_scale_f32: torch.Tensor,
    bias_int8: torch.Tensor | None = None,
    block_dim: int = 8,
    parall_num: int = 4,
) -> torch.Tensor:
    """
    INT8 output variant.
    Expected:
      x_int8: [M, K] int8 on NPU
      weight_nz_int8: NZ-packed int8 weight buffer on NPU
      scale_f32: [N] float32/float16 on NPU (float16 will be upcast internally)
      pertoken_scale_f32: [M] float32/float16 on NPU (float16 will be upcast internally)
      bias_int8: [N] int8 on NPU (optional)
    Returns:
      y_int8: [M, N] int8 on NPU
    """
    return quant_group_matmul_ext.forward_int8(
        x_int8,
        weight_nz_int8,
        scale_f32,
        pertoken_scale_f32,
        bias_int8,
        block_dim,
        parall_num,
    )
