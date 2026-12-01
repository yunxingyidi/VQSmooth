# VqDequant AscendC custom operator

Registry-invoke AscendC implementation of
`VQquant/VectorQuant/vector_quant_npu.py::dequant_forward`.

The package contains two entry points:

- `torch.ops.vq_dequant.forward`: decode to dense `[N,K]`.
- `torch.ops.vq_dequant.forward_nz`: decode directly to the physical NZ byte
  order consumed by `quant_group_matmul`.

## Semantics

Inputs:

- `indices`: prepacked `uint8 [N, G]`
- `codebook`: `int8|bfloat16 [C, K]`, with `C <= 256` and `K % G == 0`

Output:

- `weight`: same dtype as `codebook`, shape `[N, K]`

For `D = K / G`:

```text
weight[n, g * D + d] = codebook[indices[n, g], g * D + d]
```

For production W8A8 checkpoints, `forward_nz` requires `C=256`, `D=2`,
`N%32=0`, and `G%32=0`, and returns an INT8 ND container with shape
`[N/32, K/16, 16, 32]`. Its storage is equivalent to:

```python
dense.t().contiguous().view(K // 16, 16, N // 32, 32) \
    .permute(2, 0, 1, 3).contiguous()
```

## Build and install (Ascend 910B)

```bash
# From the repository root; package-only builds do not require installed OPPs.
bash custom_op/build.sh vq_dequant --package-only \
  --python=/home/zhangtairan/miniconda3/envs/VQsmooth/bin/python -j4
./custom_op/vq_dequant/build/custom_opp_openEuler_aarch64.run \
  --quiet --install-path="$ASCEND_HOME_PATH/opp"
source "$ASCEND_HOME_PATH/opp/vendors/vq_dequant_custom/bin/set_env.bash"
```

The package filename may contain `ubuntu` instead of `openEuler`, depending on
the host OS.

## PyTorch adapter and tests

The production adapter lives in `torch_adapter/`; inference imports no test code.
Build it after installing the operator package:

```bash
bash custom_op/build.sh vq_dequant \
  --python=/home/zhangtairan/miniconda3/envs/VQsmooth/bin/python -j4 --test
```

`tests/test_vq_dequant.py` is the single decode regression suite. Its 18 cases
cover exact INT8/BF16 codebook lookup, small/nonaligned shapes, direct NZ byte
layout, and metadata/input validation. The source tree no longer includes the
unrelated add-template tests, legacy UT scaffolding, or stale C++ examples.
NPU tests use `VQSMOOTH_TEST_DEVICE` (default `npu:3`).

## Current scope

On Ascend 910B, dense `forward` uses vector Gather for full 32-group tiles
with 256 codewords and `D=2`. It moves each pair as one 16-bit word for INT8
or one 32-bit word for BF16. Other shapes and partial tiles use scalar lookup.

These remain standalone dequantization operators and do not fuse VQ lookup
with INT8 matmul. `forward_nz` removes the dense transpose and ND-to-NZ
materializations between dequantization and the existing custom MatMul, while
keeping the two operators independently testable.
