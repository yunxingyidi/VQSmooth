import os

import pytest
import torch
import torch_npu  # noqa: F401

@pytest.mark.parametrize('width', [4096, 11008])
@pytest.mark.parametrize('batch,tokens', [(1, 1), (2, 43)])
def test_token_quantization(width, batch, tokens):
    from custom_op.vq_lut import quant_token

    device = os.environ.get('VQSMOOTH_TEST_DEVICE', 'npu:3')
    random = torch.randn(batch, tokens, width, generator=torch.Generator().manual_seed(73))
    ties = (torch.arange(width) % 255 - 127 + 0.5).repeat(batch, tokens, 1)
    ties[..., -1] = 127
    for values in (random, random * 1e-6, random * 8, random * 0, ties):
        x = values.bfloat16().to(device)
        scale = x.abs().amax(dim=-1, keepdim=True).clamp_(min=1e-5).div_(127)
        q = (x / scale).round().clamp(-127, 127).to(torch.int8)
        actual = quant_token(x)
        for result, reference in zip(actual, (q, scale, q.bfloat16() * scale)):
            torch.testing.assert_close(result, reference, atol=0, rtol=0)


@pytest.mark.parametrize('rows,groups', [(0, 32), (1, 32), (129, 64), (4096, 2048),
                                        (11008, 2048), (4096, 5504), (12288, 32)])
def test_split_k_gemv(rows, groups):
    from custom_op.vq_lut import pack_split_k_indices, split_k_gemv

    device = os.environ.get('VQSMOOTH_TEST_DEVICE', 'npu:3')
    rng = torch.Generator().manual_seed(75)
    x = torch.randn(2 * groups, generator=rng).bfloat16().to(device)
    codebook = torch.randn(256, 2 * groups, generator=rng).bfloat16().to(device)
    indices = torch.randint(256, (rows, groups), dtype=torch.uint8, generator=rng).to(device)
    packed = pack_split_k_indices(indices)
    actual = split_k_gemv(x, codebook, packed).float().cpu()
    table = (codebook.cpu().float() * x.cpu().float()).reshape(256, groups, 2).sum(-1)
    reference = torch.cat([table.gather(0, chunk.long()).sum(-1)
                           for chunk in indices.cpu().split(128)]).bfloat16().float()
    torch.testing.assert_close(actual, reference, rtol=0.008, atol=0.015625)


@pytest.mark.parametrize('rows,groups', [(0, 32), (1, 32), (129, 64), (513, 64), (4096, 5504), (11008, 2048)])
def test_packed_dequant(rows, groups):
    from custom_op.vq_lut import pack_split_k_indices, dequant_packed

    device = os.environ.get('VQSMOOTH_TEST_DEVICE', 'npu:3')
    rng = torch.Generator().manual_seed(127)
    ix = torch.randint(256, (rows, groups), dtype=torch.uint8, generator=rng)
    book = torch.randn(256, groups, 2, generator=rng).bfloat16()
    actual = dequant_packed(pack_split_k_indices(ix.to(device)), book.reshape(256, -1).to(device)).cpu()
    for start in range(0, rows, 128):
        expected = book[ix[start:start+128].long(), torch.arange(groups)].flatten(1)
        assert torch.equal(actual[start:start+128], expected)
    assert actual.shape == (rows, 2 * groups)


def test_packed_layer_checkpoint_layout():
    from custom_op.vq_lut import pack_split_k_indices
    from Smoothquant.group_quant import GroupQLinear

    def make_layer():
        return GroupQLinear(128, 17, 64, 8, bias=False, weight_quant=False)

    layer = make_layer()
    original = torch.randint(256, (17, 64), dtype=torch.uint8)
    layer.weight_indices.copy_(original)
    layer.weight_indices = pack_split_k_indices(layer.weight_indices)
    saved = layer.state_dict()
    assert torch.equal(saved['weight_indices'], original)
    restored = make_layer()
    restored.load_state_dict(saved, strict=True)
    assert torch.equal(restored.weight_indices, original)
    saved._metadata['']['version'] = 1
    saved['weight_indices'] = original.flip([0]).T.contiguous()
    layer.load_state_dict(saved, strict=True)
    assert torch.equal(layer.weight_indices, pack_split_k_indices(original.flip([0])))


def test_split_k_gemv_preserves_fp32_sum_tree():
    from custom_op.vq_lut import pack_split_k_indices, split_k_gemv

    # 181 rows exercise full vector tiles and a final tile with 32 + 21 rows.
    device = os.environ.get('VQSMOOTH_TEST_DEVICE', 'npu:3')
    rng = torch.Generator().manual_seed(67)
    x = torch.ones(64, dtype=torch.bfloat16)
    book = torch.zeros(256, 32, 2, dtype=torch.bfloat16)
    book[1, :, 1] = 1
    book[2, :, 0] = 2**26
    book[3, :, 1] = -(2**26)
    indices = torch.zeros(181, 32, dtype=torch.uint8)
    positions = torch.rand(181, 32, generator=rng).argsort(dim=1)[:, :3]
    indices.scatter_(1, positions, torch.tensor([1, 2, 3], dtype=torch.uint8).expand(181, 3))
    # Adding the small term before or after cancellation changes the result.
    dots = book.float().sum(dim=-1)
    values = dots[indices.long(), torch.arange(32)]
    while values.shape[1] > 1:
        values = values[:, 0::2] + values[:, 1::2]
    expected = values[:, 0].bfloat16()
    assert expected.unique().numel() == 2
    result = split_k_gemv(x.to(device), book.reshape(256, 64).to(device),
                          pack_split_k_indices(indices.to(device)))
    assert torch.equal(result.cpu(), expected)
