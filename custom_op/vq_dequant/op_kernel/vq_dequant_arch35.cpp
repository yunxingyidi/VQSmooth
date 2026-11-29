#include "arch35/vq_dequant.h"

__global__ __aicore__ void vq_dequant(GM_ADDR indices, GM_ADDR codebook, GM_ADDR output,
                                      GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(VqDequantTilingData);
    GET_TILING_DATA_WITH_STRUCT(VqDequantTilingData, tilingData, tiling);
    NsVqDequant::VqDequant<DTYPE_CODEBOOK> op;
    op.Init(indices, codebook, output, &tilingData);
    op.Process();
}
