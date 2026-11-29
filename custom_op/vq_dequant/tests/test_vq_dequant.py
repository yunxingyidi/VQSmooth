"""Real decode/layout regression tests; golden is a CPU codebook lookup."""
import os

import pytest
import torch
import torch_npu  # noqa: F401

from Smoothquant.group_quant import _load_vq_dequant_op

_load_vq_dequant_op()
DEVICE = os.environ.get('VQSMOOTH_TEST_DEVICE', 'npu:3')


def inputs(n, g, c, k, dtype):
    generator = torch.Generator().manual_seed(17)
    indices = torch.randint(c, (n, g), generator=generator, dtype=torch.uint8)
    codebook = torch.randint(-100, 100, (c, k), generator=generator).to(dtype)
    return indices, codebook


def golden(indices, codebook):
    n, g = indices.shape
    k = codebook.shape[1]
    group = torch.arange(k) // (k // g)
    return codebook[indices[:, group].long(), torch.arange(k)]


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
@pytest.mark.parametrize('shape', [(3, 2, 4, 4), (33, 16, 256, 32), (64, 32, 256, 64), (5, 3, 16, 12)])
@pytest.mark.parametrize('dtype', [torch.int8, torch.bfloat16])
def test_dense(shape, dtype):
    torch.npu.set_device(DEVICE)
    indices, codebook = inputs(*shape, dtype)
    actual = torch.ops.vq_dequant.forward(indices.to(DEVICE), codebook.to(DEVICE)).cpu()
    assert actual.dtype == dtype
    assert torch.equal(actual, golden(indices, codebook))


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
@pytest.mark.parametrize('n,g', [(32, 32), (64, 64)])
def test_nz(n, g):
    torch.npu.set_device(DEVICE)
    k = 2 * g
    indices, codebook = inputs(n, g, 256, k, torch.int8)
    dense = golden(indices, codebook)
    expected = dense.t().contiguous().view(k // 16, 16, n // 32, 32).permute(2, 0, 1, 3).contiguous()
    actual = torch.ops.vq_dequant.forward_nz(indices.to(DEVICE), codebook.to(DEVICE)).cpu()
    assert torch.equal(actual, expected)


@pytest.mark.parametrize('case', ['rank', 'index_dtype', 'codebook_dtype', 'zero_groups', 'group_width', 'codebook_rows'])
def test_meta_validation(case):
    indices = torch.empty(3, 2, dtype=torch.uint8, device='meta')
    codebook = torch.empty(4, 4, dtype=torch.int8, device='meta')
    if case == 'rank': indices = indices.unsqueeze(0)
    if case == 'index_dtype': indices = indices.int()
    if case == 'codebook_dtype': codebook = codebook.float()
    if case == 'zero_groups': indices = torch.empty(3, 0, dtype=torch.uint8, device='meta')
    if case == 'group_width': codebook = torch.empty(4, 5, dtype=torch.int8, device='meta')
    if case == 'codebook_rows': codebook = torch.empty(257, 4, dtype=torch.int8, device='meta')
    with pytest.raises(RuntimeError):
        torch.ops.vq_dequant.forward(indices, codebook)


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
def test_npu_rejects_wrong_index_dtype():
    torch.npu.set_device(DEVICE)
    indices = torch.zeros(3, 2, dtype=torch.int32, device=DEVICE)
    codebook = torch.zeros(4, 4, dtype=torch.int8, device=DEVICE)
    with pytest.raises(RuntimeError, match='uint8'):
        torch.ops.vq_dequant.forward(indices, codebook)


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
def test_nz_rejects_unaligned_output():
    torch.npu.set_device(DEVICE)
    indices = torch.zeros(16, 32, dtype=torch.uint8, device=DEVICE)
    codebook = torch.zeros(256, 64, dtype=torch.int8, device=DEVICE)
    with pytest.raises(RuntimeError, match='N%32'):
        torch.ops.vq_dequant.forward_nz(indices, codebook)
