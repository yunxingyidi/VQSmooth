#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../../op_kernel/arch22/vq_dequant_tiling_data.h"

#include <limits>

namespace optiling {
static ge::graphStatus VqDequantTilingFunc(gert::TilingContext* context)
{
    auto indicesShape = context->GetInputShape(0);
    auto codebookShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, codebookShape);
    const auto& indices = indicesShape->GetStorageShape();
    const auto& codebook = codebookShape->GetStorageShape();
    OP_CHECK_IF(indices.GetDimNum() != 2 || codebook.GetDimNum() != 2,
                OP_LOGE(context, "VqDequant expects rank-2 inputs"), return ge::GRAPH_FAILED);

    // indices are prepacked once as [N, G], so every output row reads a
    // contiguous group-index span.
    const int64_t outFeatures = indices.GetDim(0);
    const int64_t groups = indices.GetDim(1);
    const int64_t codebookSize = codebook.GetDim(0);
    const int64_t inFeatures = codebook.GetDim(1);
    OP_CHECK_IF(groups <= 0 || outFeatures < 0 || codebookSize <= 0 || codebookSize > 256 ||
                    inFeatures < 0 || (groups != 0 && inFeatures % groups != 0),
                OP_LOGE(context, "invalid shape G=%ld N=%ld C=%ld K=%ld",
                       groups, outFeatures, codebookSize, inFeatures), return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    int64_t coreNum = platform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum <= 0, OP_LOGE(context, "AIV core count is zero"), return ge::GRAPH_FAILED);

    auto tiling = context->GetTilingData<VqDequantTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(inFeatures != 0 && outFeatures > std::numeric_limits<int64_t>::max() / inFeatures,
                OP_LOGE(context, "output element count overflows int64: N=%ld K=%ld",
                        outFeatures, inFeatures), return ge::GRAPH_FAILED);
    const int64_t total = outFeatures * inFeatures;
    tiling->totalNum = total;
    tiling->groups = groups;
    tiling->outFeatures = outFeatures;
    tiling->codebookSize = codebookSize;
    tiling->inFeatures = inFeatures;
    tiling->groupWidth = inFeatures / groups;
    // VQ model weights predominantly use sub-vector D=2.  These tiles keep
    // codebook/index/output working sets below 52 KiB for BF16 and avoid all
    // scalar GM GetValue/SetValue accesses in the kernel.
    tiling->nTile = 128;
    // Keep one codebook row at <= 64 elements (64 B INT8 / 128 B BF16).
    // The complete [C, gTile, D] cache is then <= 32 KiB for BF16.
    constexpr int64_t kCodebookRowTileElems = 64;
    const int64_t maxGroupsPerTile = tiling->groupWidth >= kCodebookRowTileElems ? 1 :
        kCodebookRowTileElems / tiling->groupWidth;
    tiling->gTile = groups < maxGroupsPerTile ? groups : maxGroupsPerTile;
    const int64_t usedCores = outFeatures == 0 ? 1 :
        (outFeatures < coreNum ? outFeatures : coreNum);
    tiling->rowsPerCore = outFeatures == 0 ? 0 :
        (outFeatures + usedCores - 1) / usedCores;
    auto inputDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const int64_t typeSize = inputDesc->GetDataType() == ge::DT_BF16 ? 2 : 1;
    const int64_t elementAlign = 32 / typeSize;
    const int64_t rawBlock = total == 0 ? 0 : (total + usedCores - 1) / usedCores;
    tiling->blockFactor = total == 0 ? 0 :
        ((rawBlock + elementAlign - 1) / elementAlign) * elementAlign;
    context->SetBlockDim(usedCores);
    context->SetTilingKey(0);
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForVqDequant(gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; }
struct VqDequantCompileInfo {};
IMPL_OP_OPTILING(VqDequant)
    .Tiling(VqDequantTilingFunc)
    .TilingParse<VqDequantCompileInfo>(TilingParseForVqDequant);
} // namespace optiling
