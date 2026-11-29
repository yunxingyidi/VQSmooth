from pathlib import Path
import os

import pytest
import torch
import torch_npu  # noqa: F401

DEVICE = os.environ.get('VQSMOOTH_TEST_DEVICE', 'npu:3')
SHAPES = [(0, 9, 4), (1, 1, 1), (2, 7, 4), (3, 129, 16), (2, 4096, 16), (1, 16384, 8), (3, 17, 1), (3, 16, 7), (3, 1023, 8), (3, 1025, 9), (2, 11008, 16), (2, 31, 255), (2, 33, 256), (2, 16384, 256)]
DTYPES = [torch.float32]
torch.ops.load_library(str(Path(__file__).parent / 'build/libop_vq_kmeans_init.so'))


def test_interface():
    assert hasattr(torch.ops.op_vq_kmeans_init, 'initialize')


def check_sampling(points, uniforms, centers, indices):
    # CPU reference checks the conditional distribution along the actual
    # selected trajectory, avoiding propagation of near-boundary differences.
    points, uniforms = points.cpu(), uniforms.cpu()
    centers, indices = centers.cpu(), indices.cpu().long()
    g, _, r = points.shape
    k = uniforms.shape[1]
    assert centers.shape == (g, k, 2) and centers.dtype == torch.float16
    assert indices.shape == (g, k)
    if g == 0:
        return
    assert indices.min() >= 0 and indices.max() < r
    assert torch.equal(indices[:, 0], torch.zeros(g, dtype=torch.int64))
    gathered = torch.gather(points, 2, indices[:, None, :].expand(-1, 2, -1)).transpose(1, 2).half()
    assert torch.equal(gathered, centers)
    nearest = torch.full((g, r), float('inf'))
    for step in range(k - 1):
        chosen = torch.gather(points, 2, indices[:, step, None, None].expand(-1, 2, 1))
        distance = ((points - chosen).square().sum(1).sqrt()).half().float()
        nearest = torch.minimum(nearest, distance)
        cdf = nearest.cumsum(-1)
        total = cdf[:, -1]
        next_index = indices[:, step + 1]
        right = cdf.gather(1, next_index[:, None]).squeeze(1)
        left = right - nearest.gather(1, next_index[:, None]).squeeze(1)
        nonzero = total > 0
        assert torch.equal(next_index[~nonzero], torch.zeros_like(next_index[~nonzero]))
        u = uniforms[:, step + 1]
        assert ((left[nonzero] / total[nonzero]) <= u[nonzero] + 2e-5).all()
        assert ((right[nonzero] / total[nonzero]) >= u[nonzero] - 2e-5).all()


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
@pytest.mark.parametrize('shape', SHAPES)
@pytest.mark.parametrize('dtype', DTYPES)
def test_random(shape, dtype):
    torch.npu.set_device(DEVICE)
    g, r, k = shape
    gen = torch.Generator().manual_seed(39)
    points = torch.randn(g, 2, r, dtype=dtype, generator=gen) * 0.02
    uniforms = torch.rand(g, k, generator=gen)
    actual, indices = torch.ops.op_vq_kmeans_init.initialize(points.to(DEVICE), uniforms.to(DEVICE))
    torch.npu.synchronize()
    check_sampling(points, uniforms, actual, indices)


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
@pytest.mark.parametrize('u,expected', [(0., 0), (0.25, 1), (0.5, 2), (0.75, 3)])
def test_exact_boundary(u, expected):
    torch.npu.set_device(DEVICE)
    points = torch.tensor([[[0., 1., 1., 2.], [0., 0., 0., 0.]]]).repeat(3, 1, 1).to(DEVICE)
    uniforms = torch.tensor([[0., u]]).repeat(3, 1).to(DEVICE)
    centers, indices = torch.ops.op_vq_kmeans_init.initialize(points, uniforms)
    assert torch.equal(indices.cpu()[:, 1], torch.full((3,), expected, dtype=torch.int32))
    check_sampling(points, uniforms, centers, indices)


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
def test_identical_and_more_centers_than_points():
    torch.npu.set_device(DEVICE)
    points = torch.full((3, 2, 5), 0.125, device=DEVICE)
    uniforms = torch.rand(3, 256, device=DEVICE)
    centers, indices = torch.ops.op_vq_kmeans_init.initialize(points, uniforms)
    assert torch.equal(indices.cpu(), torch.zeros(3, 256, dtype=torch.int32))
    assert torch.equal(centers.cpu(), torch.full((3, 256, 2), 0.125, dtype=torch.float16))


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
@pytest.mark.parametrize('case', ['dtype', 'noncontiguous', 'rows', 'centers', 'groups', 'device'])
def test_invalid_metadata(case):
    torch.npu.set_device(DEVICE)
    points = torch.ones(2, 2, 16, device=DEVICE)
    uniforms = torch.rand(2, 4, device=DEVICE)
    if case == 'dtype': points = points.half()
    if case == 'noncontiguous': points = points[:, :, ::2]
    if case == 'rows': points = points[:, :, :0].contiguous()
    if case == 'centers': uniforms = torch.rand(2, 257, device=DEVICE)
    if case == 'groups': uniforms = torch.rand(3, 4, device=DEVICE)
    if case == 'device': uniforms = uniforms.cpu()
    with pytest.raises(RuntimeError):
        torch.ops.op_vq_kmeans_init.initialize(points, uniforms)


@pytest.mark.skipif(not torch.npu.is_available(), reason='NPU required')
def test_wrapper_and_kmeans_integration(monkeypatch):
    from custom_op.vq_kmeans_init import initialize
    from VQquant.vector_quant import kpp_parallel_sampled, kmeans_vq
    torch.npu.set_device(DEVICE)
    points = torch.randn(64, 4, 2, device=DEVICE).transpose(0, 1)
    assert not points.is_contiguous()
    monkeypatch.setenv('VQSMOOTH_KPP_BACKEND', 'ascendc')
    centers = kpp_parallel_sampled(points, 8)
    assert centers.shape == (4, 8, 2)
    kmeans_vq(points, centers, iters=2, assignment_chunk_size=2)
    assert torch.isfinite(centers).all().item()
    for bad in [float('nan'), float('inf'), 16385.0]:
        invalid = torch.full((1, 8, 2), bad, device=DEVICE)
        with pytest.raises(ValueError):
            initialize(invalid, 4)
