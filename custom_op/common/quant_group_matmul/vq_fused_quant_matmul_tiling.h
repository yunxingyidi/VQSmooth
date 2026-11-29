#ifndef VQ_FUSED_QUANT_MATMUL_TILING_H
#define VQ_FUSED_QUANT_MATMUL_TILING_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

// Correctness-first tiling contract. The first fused kernel supports the
// deployed VQ format C=256, D=2 and partitions the flattened [M,N] output
// across all AIV sub-blocks.
struct VqFusedQuantMatmulTilingData {
    uint32_t blockDim;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t groups;
    uint32_t codebookSize;
    uint32_t groupWidth;
    uint32_t tileN;
    uint32_t coreN;
    uint32_t workspaceCoreStride;
    uint32_t reserved;
    TCubeTiling mmTilingData;
};

#endif
