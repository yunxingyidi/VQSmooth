# VQSmooth custom operators

For Llama 2 7B with BF16 codebooks, build the `vq_lut` target. It provides
three PyTorch operations in `torch.ops.op_vq_lut`: `quant_token` performs
activation quantization and reconstruction, `dequant_packed` reconstructs
prefill weights, and `split_k_gemv` runs both decode kernels in one call.

```bash
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
VQSMOOTH_TEST_DEVICE=npu:0 bash custom_op/build.sh vq_lut --test --python="$(command -v python)"
```

The direct-launch library includes the shared packed dequantization kernel
from `vq_dequant/op_kernel/arch22`. Registry installation is only needed
for the separate Registry interfaces below. See the [inference guide](../README.md).

| Project | Role | Output |
| --- | --- | --- |
| `vq_dequant/` | Dense/NZ VQ weight decode | OPP package + PyTorch adapter |
| `quant_group_matmul/` | FP16/INT8 quant matmul and decode-only VQ GEMV | OPP package + PyTorch adapter |
| `quant_group_matmul_direct_reference/` | Optional direct runtime and comparison path | Kernel library + Python extension |
| `vq_kmeans_init/` | Optional D=2 offline center initialization | PyTorch kernel library |
| `vq_lut/` | Vector lookup and FP32 reduction for the D=2 decode LUT | PyTorch kernel library |

## Shared structure

- `build.sh`: one configure/build entry, Python selection, SoC, jobs and test dispatch.
- `cmake/RegistryPackage.cmake`: CANN SDK packaging for both Registry projects.
- `cmake/AscendTorch.cmake`: Python/Torch/torch_npu discovery, ABI flags, headers,
  library paths and Registry adapter construction.
- `common/quant_group_matmul/`: shared production kernels and host/device tiling ABI.

Each project has its own build directory because the CANN SDK creates package-
specific targets. Registry host/kernel files and direct launch wrappers use the
common math implementation; their interface code stays with each project.
The old vendored CANN CMake helpers, TensorFlow template and installer scripts
have been replaced by the installed SDK's packaging implementation.

## Build

```bash
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
bash custom_op/build.sh all \
  --python=/home/zhangtairan/miniconda3/envs/VQsmooth/bin/python -j4 --test
```

Registry adapters link the installed OPP libraries. On a fresh environment,
first build `registry`, install the two generated `.run` packages, then build
`all`. The build entry itself does not install packages.

Targets:

- `registry`: build both OPP packages, without Torch adapters.
- `adapters`: build the two Registry/PyTorch libraries.
- `vq_dequant`, `quant_group_matmul`: build one package and its adapter.
- `vq_kmeans_init`: build the offline initialization library.
- `vq_lut`: build the 910B lookup and reduction library.
- `direct`: build/install the local direct kernel library and Python extension.
- `all`: build all projects and both adapters.

The common entry defaults to `ascend910b`; the decode project also accepts its
existing `ascend910_93` and `ascend950` configurations. Offline initialization
and the retained direct runtime target 910B. `--test` supports `all`,
`vq_dequant`, `vq_kmeans_init` and `vq_lut`. Tests use `VQSMOOTH_TEST_DEVICE` (default npu:3).
The two project-local `build.sh` files are compatibility forwarders.
CANN 8.5's legacy direct kernel helper mutates preprocessing objects, so the
`direct` stage uses a fresh kernel build directory each time. Its Python
extension cache is retained. Registry and native ASC projects keep their
independent build directories for incremental builds.

OPP packages are emitted in each Registry project's `build/` directory;
adapter paths stay `torch_adapter/build/`. Direct kernels stay in
`quant_group_matmul_direct_reference/KernelLaunch/out/`.

## Runtime

The separate W8A8 Registry interface uses ACLNN by default. Set `VQSMOOTH_USE_DIRECT_OP=1` for the
retained direct runtime, or `VQSMOOTH_QUANT_MATMUL_REGISTRY_LIB` to choose another
matmul adapter. The two packages retain their existing vendor names and API
symbols; `Smoothquant/group_quant.py` preloads their absolute op-api paths
because both use the SONAME `libcust_opapi.so`.

Offline initialization remains opt-in through `VQSMOOTH_KPP_BACKEND=ascendc`.
Its numerical/sampling contract and measured performance are documented in
`vq_kmeans_init/README.md`.
