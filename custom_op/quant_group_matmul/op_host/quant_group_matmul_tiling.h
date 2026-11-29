#ifndef QUANT_GROUP_MATMUL_TILING_H
#define QUANT_GROUP_MATMUL_TILING_H

#include "register/tilingdata_base.h"
#include "tiling/tiling_api.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(QuantGroupMatmulTilingData)
  TILING_DATA_FIELD_DEF(uint32_t, coreNum);
  TILING_DATA_FIELD_DEF(uint32_t, groupNum);
  TILING_DATA_FIELD_DEF(uint32_t, totalInGroup);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, ubCalSize);
  TILING_DATA_FIELD_DEF(uint32_t, ubRestBytes);
  TILING_DATA_FIELD_DEF(uint32_t, parallNum);
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTilingData);
END_TILING_DATA_DEF;

BEGIN_TILING_DATA_DEF(VqFusedQuantMatmulTilingDataRegistry)
  TILING_DATA_FIELD_DEF(uint32_t, blockDim);
  TILING_DATA_FIELD_DEF(uint32_t, m);
  TILING_DATA_FIELD_DEF(uint32_t, n);
  TILING_DATA_FIELD_DEF(uint32_t, k);
  TILING_DATA_FIELD_DEF(uint32_t, groups);
  TILING_DATA_FIELD_DEF(uint32_t, codebookSize);
  TILING_DATA_FIELD_DEF(uint32_t, groupWidth);
  TILING_DATA_FIELD_DEF(uint32_t, tileN);
  TILING_DATA_FIELD_DEF(uint32_t, coreN);
  TILING_DATA_FIELD_DEF(uint32_t, workspaceCoreStride);
  TILING_DATA_FIELD_DEF(uint32_t, reserved);
  TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, mmTilingData);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QuantGroupMatmul, QuantGroupMatmulTilingData)
REGISTER_TILING_DATA_CLASS(QuantGroupMatmulInt8, QuantGroupMatmulTilingData)
REGISTER_TILING_DATA_CLASS(VqFusedQuantMatmul, VqFusedQuantMatmulTilingDataRegistry)
} // namespace optiling

#endif
