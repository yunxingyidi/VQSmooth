"""Ascend 910B VQ lookup and fused single-token GEMV."""
from functools import lru_cache
from pathlib import Path

import torch


@lru_cache(maxsize=1)
def _load():
    library = Path(__file__).parent / 'build/libop_vq_lut.so'
    if not library.is_file():
        raise RuntimeError('Build the LUT kernel with custom_op/build.sh vq_lut')
    torch.ops.load_library(str(library))


def quant_token(x):
    _load()
    return torch.ops.op_vq_lut.quant_token(x)


def pack_split_k_indices(indices):
    rows, groups = indices.shape
    return indices.reshape(rows, groups // 32, 32).transpose(0, 1).contiguous()


def split_k_gemv(x, codebook, packed_indices):
    _load()
    return torch.ops.op_vq_lut.split_k_gemv(x, codebook, packed_indices)


def dequant_packed(indices, codebook):
    _load()
    return torch.ops.op_vq_lut.dequant_packed(indices, codebook)
