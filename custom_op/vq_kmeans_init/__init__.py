"""Opt-in, bounded-domain D=2 VQ center initialization on Ascend 910B."""
from pathlib import Path
import threading

import torch

_LOADED = False
_LOAD_LOCK = threading.Lock()


def initialize(points, k):
    """Return FP16 centers and INT32 source indices for FP32 [G,R,2] points.

    Sampling uses FP32 cumulative weight arithmetic. This intentionally differs
    from legacy torch initialization's FP16-normalized CDF. Uniforms use one
    group-major [G,K] draw; column zero is unused because center zero is fixed.
    """
    global _LOADED
    if points.device.type != 'npu' or points.dtype != torch.float32:
        raise ValueError('AscendC initialization requires FP32 points on NPU')
    if points.ndim != 3 or points.shape[-1] != 2 or not 1 <= points.shape[1] <= 16384:
        raise ValueError('AscendC initialization requires [G,R,2], 1<=R<=16384')
    if not 1 <= k <= 256:
        raise ValueError('AscendC initialization requires 1<=K<=256')
    if '910B' not in torch.npu.get_device_name(points.device):
        raise ValueError('AscendC initialization is built for Ascend 910B')
    if points.numel():
        if not torch.isfinite(points).all().item() or points.abs().max().item() > 16384:
            raise ValueError('AscendC initialization requires finite points with abs(x)<=16384')
    with _LOAD_LOCK:
        if not _LOADED:
            library = Path(__file__).parent / 'build/libop_vq_kmeans_init.so'
            if not library.is_file():
                raise RuntimeError(f'Build custom_op/vq_kmeans_init first: {library}')
            torch.ops.load_library(str(library))
            _LOADED = True
    packed = points.transpose(1, 2).contiguous()
    uniforms = torch.rand((points.shape[0], k), device=points.device, dtype=torch.float32)
    return torch.ops.op_vq_kmeans_init.initialize(packed, uniforms)
