# VQ center initialization on Ascend 910B

This optional Ascend C operator accelerates the D=2 center initialization in `VQquant/vector_quant.py`. It fuses nearest-distance updates and weighted center sampling inside one kernel. It does not replace Lloyd assignment or centroid updates.

## Build and test

```bash
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
VQSMOOTH_TEST_DEVICE=npu:3 bash custom_op/build.sh vq_kmeans_init \
  --python=/home/zhangtairan/miniconda3/envs/VQsmooth/bin/python -j4 --test
```

This builds a local PyTorch library; it does not install or replace OPP packages.

## Use during offline quantization

Set `VQSMOOTH_KPP_BACKEND=ascendc` when invoking `ppl_eval.py`. The default remains `torch`; `VQSMOOTH_KPP_BATCH_GROUPS` applies only to that legacy backend. The Ascend C loader validates the numerical input domain, packs the points once and draws uniforms in group-major order.

The Python entry `initialize(points,k)` accepts FP32 NPU points `[G,R,2]`, with `1<=R<=16384`, `1<=K<=256`, finite values and `abs(x)<=16384`. It returns FP16 centers and INT32 source indices. See the definition and design under `docs/vq_kmeans_init/` for the raw operator layout and numerical contract.

## Numerical behavior

Both backends retain the project's Euclidean-distance weighting. The native operator samples with FP32 weight accumulation; legacy initialization normalizes to FP16 before its cumulative sum and uses `cdist`. Random draws also have different layouts. Initial centers are therefore not generally bitwise identical across backends. Identical-point input deterministically selects point zero in the native implementation.

The default backend remains unchanged while full-model accuracy is evaluated. The independent full-model checkpoint run started before this operator was added uses the legacy torch backend.

## Measurements

`performance.json` records warm measurements on an Ascend 910B3 for 128 groups, 4096 points and 256 two-dimensional centers. Three repeated samples exclude first-use compilation. The legacy initializer median is 207.42 ms, the fused Python wrapper including checks/packing/random draws is 3.28 ms, and the kernel call is 2.67 ms: about 63.2x for initialization, not for whole-model quantization.

For three fixed random seeds, reconstruction MSE after ten unchanged Lloyd iterations is 0.963x, 1.008x and 1.037x the legacy result. These small synthetic checks do not establish full-model PPL parity. Other NPUs were running the independent full-model quantization job; these measurements are not an isolated-machine throughput result.

Including initialization, ten unchanged Lloyd iterations and the final assignment on the same shape, the legacy median is 670.89 ms and the optional native initialization path is 466.74 ms: 1.44x for that quantization-stage sample. This is not a full Llama model timing. Fresh-build validation passes all 27 NPU tests.
