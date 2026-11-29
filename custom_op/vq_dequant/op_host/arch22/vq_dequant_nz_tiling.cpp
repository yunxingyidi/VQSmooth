#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch22/vq_dequant_nz_tiling_data.h"

namespace optiling {
static ge::graphStatus VqDequantNzTilingFunc(gert::TilingContext* context)
{
    auto indicesShape = context->GetInputShape(0);
    auto codebookShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, codebookShape);
    const auto& indices = indicesShape->GetStorageShape();
    const auto& codebook = codebookShape->GetStorageShape();
    OP_CHECK_IF(indices.GetDimNum() != 2 || codebook.GetDimNum() != 2,
                OP_LOGE(context, "VqDequantNz expects rank-2 inputs"), return ge::GRAPH_FAILED);

    const int64_t n = indices.GetDim(0);
    const int64_t groups = indices.GetDim(1);
    const int64_t codebookSize = codebook.GetDim(0);
    const int64_t k = codebook.GetDim(1);
    OP_CHECK_IF(n <= 0 || groups <= 0 || codebookSize != 256 || k <= 0 ||
                    k != groups * 2 || n % 32 != 0 || k % 16 != 0 || groups % 32 != 0,
                OP_LOGE(context,
                    "VqDequantNz requires C=256,D=2,N%%32=0,K%%16=0,G%%32=0; got N=%ld G=%ld C=%ld K=%ld",
                    n, groups, codebookSize, k), return ge::GRAPH_FAILED);

    auto inputDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_IF(inputDesc->GetDataType() != ge::DT_INT8,
                OP_LOGE(context, "VqDequantNz only supports int8 codebook"), return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    const int64_t maxCores = platform.GetCoreNumAiv();
    OP_CHECK_IF(maxCores <= 0, OP_LOGE(context, "AIV core count is zero"), return ge::GRAPH_FAILED);
    const int64_t nBlocks = n / 32;
    const int64_t usedCores = nBlocks < maxCores ? nBlocks : maxCores;

    auto tiling = context->GetTilingData<VqDequantNzTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->groups = groups;
    tiling->outFeatures = n;
    tiling->codebookSize = codebookSize;
    tiling->inFeatures = k;
    tiling->usedCores = usedCores;
    tiling->nTile = 64;
    tiling->gTile = 32;
    context->SetBlockDim(usedCores);
    context->SetTilingKey(0);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForVqDequantNz(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
struct VqDequantNzCompileInfo {};
IMPL_OP_OPTILING(VqDequantNz)
    .Tiling(VqDequantNzTilingFunc)
    .TilingParse<VqDequantNzCompileInfo>(TilingParseForVqDequantNz);
} // namespace optiling
