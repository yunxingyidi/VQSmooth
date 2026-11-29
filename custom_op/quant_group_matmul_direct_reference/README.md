# Direct-launch runtime

This directory provides the optional direct-launch PyTorch extension for
QuantGroupMatmul, QuantGroupMatmulInt8 and decode-only VQ GEMV. The build compiles kernel and
tiling sources directly from
`../common/quant_group_matmul/`, also used by Registry wrappers. The application defaults to Registry/ACLNN;
`VQSMOOTH_USE_DIRECT_OP=1` selects this runtime.

The obsolete CPU executable, experimental Cube/KFC dataflows and plotting/
sweep scripts have been removed. This build retains the production AIV GEMV
path. Historical standalone diagnostic probes have also been removed.

```bash
source /home/zhangtairan/Ascend/cann-8.5.1/set_env.sh
bash custom_op/build.sh direct \
  --python=/home/zhangtairan/miniconda3/envs/VQsmooth/bin/python -j4
```

Before using the extension, add `KernelLaunch/out/lib64` to `LD_LIBRARY_PATH`.
VQ GEMV supports M=1, K divisible by256, and N divisible by16. For prefill use
ordinary dequantization plus quantized matrix multiplication.
