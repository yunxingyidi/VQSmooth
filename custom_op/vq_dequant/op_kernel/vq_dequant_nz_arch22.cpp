#include "arch22/vq_dequant_nz.h"

__global__ __aicore__ void vq_dequant_nz(GM_ADDR indices, GM_ADDR codebook, GM_ADDR output,
                                         GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(VqDequantNzTilingData);
    GET_TILING_DATA_WITH_STRUCT(VqDequantNzTilingData, tilingData, tiling);
    NsVqDequantNz::VqDequantNz op;
    op.Init(indices, codebook, output, &tilingData);
    op.Process();
}
